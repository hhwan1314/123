#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开盘涨停可能性检测与排序工具

运行方式:
    python main.py [显示数量] [--fast] [--full]

示例:
    python main.py 30 --fast   # 快速模式，仅用实时行情
    python main.py 50 --full   # 完整模式，含板块、历史涨停频次

免责声明:
    1. 本程序仅供学习、研究与技术交流使用，不构成任何投资建议。
    2. 股市有风险，入市需谨慎。任何程序都无法保证盈利或预测涨停。
    3. 用户应自行承担所有交易决策与后果。
"""

import argparse
import time
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

import akshare as ak
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class StockScore:
    """单只股票的涨停评分结果"""

    code: str
    name: str
    latest_price: float
    pre_close: float
    change_pct: float
    limit_pct: float
    distance_to_limit_pct: float
    volume_ratio: float
    turnover: float
    bid_ask_ratio: float
    market_cap: float
    sector: str
    sector_rank: int
    historical_limit_freq: float
    score: float


class LimitUpDetector:
    """A 股开盘涨停可能性检测器"""

    def __init__(self, top_n: int = 30, fast_mode: bool = True, demo_mode: bool = False):
        self.top_n = top_n
        self.fast_mode = fast_mode
        self.demo_mode = demo_mode
        self.trade_date = datetime.now().strftime("%Y%m%d")
        self.sector_cache: Dict[str, str] = {}
        self.sector_rank_map: Dict[str, int] = {}

    @staticmethod
    def generate_demo_data(n: int = 500) -> pd.DataFrame:
        """生成模拟 A 股实时行情，用于无网络环境验证程序逻辑"""
        logger.warning("当前使用 DEMO 数据（模拟行情），仅供验证程序结构。")
        np.random.seed(42)
        sectors = [
            "半导体", "软件开发", "通信设备", "电力", "银行",
            "汽车整车", "化学制品", "医疗器械", "传媒", "专用设备",
        ]
        data = []
        for i in range(n):
            code_prefix = np.random.choice(["00", "60", "30", "68"], p=[0.35, 0.35, 0.2, 0.1])
            code = f"{code_prefix}{np.random.randint(1000, 9999):04d}"
            name = f"DEMO{i:04d}"
            pre_close = round(np.random.uniform(5, 100), 2)
            limit_pct = 20.0 if code.startswith(("300", "301", "688")) else 10.0
            # 随机涨幅，少数股票接近涨停
            change_pct = np.random.normal(0, 3)
            if np.random.rand() < 0.08:
                change_pct = limit_pct - np.random.uniform(0, 1.5)
            elif np.random.rand() < 0.15:
                change_pct = limit_pct * 0.7 + np.random.uniform(0, 2)
            latest_price = round(pre_close * (1 + change_pct / 100), 2)
            data.append(
                {
                    "code": code,
                    "name": name,
                    "latest_price": latest_price,
                    "pre_close": pre_close,
                    "change_pct": round(change_pct, 2),
                    "volume": np.random.randint(10000, 10000000),
                    "turnover": np.random.randint(1000000, 1000000000),
                    "volume_ratio": round(np.random.exponential(2) + 0.5, 2),
                    "turnover_rate": round(np.random.uniform(0.5, 20), 2),
                    "rise_speed": round(np.random.exponential(1), 2),
                    "change_5min": round(np.random.normal(0, 1.5), 2),
                    "float_market_cap": np.random.choice(
                        [np.random.uniform(1e9, 5e9), np.random.uniform(5e9, 5e10)]
                    ),
                    "market_cap": np.random.uniform(1e9, 1e11),
                    "sector": np.random.choice(sectors),
                }
            )
        return pd.DataFrame(data)

    def get_stock_list(self) -> pd.DataFrame:
        """获取 A 股实时行情；demo 模式下使用模拟数据"""
        if self.demo_mode:
            return self.generate_demo_data()
        logger.info("正在获取 A 股实时行情...")
        df = ak.stock_zh_a_spot_em()
        cols = {
            "代码": "code",
            "名称": "name",
            "最新价": "latest_price",
            "涨跌幅": "change_pct",
            "涨跌额": "change_amount",
            "成交量": "volume",
            "成交额": "turnover",
            "振幅": "amplitude",
            "最高": "high",
            "最低": "low",
            "今开": "open",
            "昨收": "pre_close",
            "量比": "volume_ratio",
            "换手率": "turnover_rate",
            "市盈率-动态": "pe",
            "市净率": "pb",
            "总市值": "market_cap",
            "流通市值": "float_market_cap",
            "涨速": "rise_speed",
            "5分钟涨跌": "change_5min",
            "60日涨跌幅": "change_60d",
            "年初至今涨跌幅": "change_ytd",
        }
        df = df.rename(columns=cols)
        df = df.dropna(subset=["latest_price", "pre_close"])
        df = df[df["latest_price"] > 0]
        return df

    @staticmethod
    def get_limit_pct(code: str, name: str = "") -> float:
        """根据代码与名称判断涨停幅度"""
        if "ST" in name or "st" in name:
            return 5.0
        if code.startswith(("688", "300", "301")):
            return 20.0
        return 10.0

    def build_sector_mapping(self, codes: List[str]) -> None:
        """为候选股票建立行业归属与板块排名"""
        logger.info("正在建立股票行业映射...")
        sector_changes = []
        for code in codes:
            try:
                info = ak.stock_individual_info_em(symbol=code)
                # 同花顺个股资料中通常包含"行业"
                industry = ""
                for _, row in info.iterrows():
                    if row.get("item") == "行业":
                        industry = str(row.get("value", ""))
                        break
                self.sector_cache[code] = industry
            except Exception as e:
                logger.debug(f"获取 {code} 个股资料失败: {e}")
                self.sector_cache[code] = ""
            time.sleep(0.05)

        # 获取行业板块实时涨幅并排名
        try:
            industries = ak.stock_board_industry_name_em()
            for _, row in industries.iterrows():
                name = row.get("板块名称", "")
                change = row.get("涨跌幅", np.nan)
                if name:
                    sector_changes.append({"sector": name, "change": change})
            sector_df = pd.DataFrame(sector_changes).dropna(subset=["change"])
            sector_df["sector_rank"] = sector_df["change"].rank(ascending=False)
            self.sector_rank_map = sector_df.set_index("sector")["sector_rank"].to_dict()
        except Exception as e:
            logger.warning(f"获取行业板块涨幅失败: {e}")
            self.sector_rank_map = {}

    def fetch_historical_limit_freq(self, code: str) -> float:
        """近 60 个交易日涨停次数占比"""
        if self.demo_mode:
            return round(np.random.beta(2, 10), 3)
        try:
            hist = ak.stock_zh_a_hist(
                symbol=code, period="daily", start_date="", end_date="", adjust="qfq"
            )
            if hist is None or hist.empty:
                return 0.0
            hist = hist.tail(60)
            limit = self.get_limit_pct(code)
            limit_count = (hist["涨跌幅"] >= limit * 0.99).sum()
            return limit_count / len(hist)
        except Exception as e:
            logger.debug(f"获取 {code} 历史数据失败: {e}")
            return 0.0

    def compute_bid_ask_ratio(self, code: str) -> float:
        """盘口买卖力量比（委买总量 / 委卖总量）"""
        if self.demo_mode:
            return round(np.random.uniform(0.5, 5.0), 2)
        try:
            tick = ak.stock_bid_ask_em(symbol=code)
            buy_cols = [c for c in tick.columns if "买" in c and "量" in c]
            sell_cols = [c for c in tick.columns if "卖" in c and "量" in c]
            buy_vol = pd.to_numeric(tick[buy_cols].values.flatten(), errors="coerce").sum()
            sell_vol = pd.to_numeric(tick[sell_cols].values.flatten(), errors="coerce").sum()
            if sell_vol == 0:
                return 99.0
            return float(buy_vol / sell_vol)
        except Exception as e:
            logger.debug(f"获取 {code} 盘口失败: {e}")
            return 1.0

    def compute_score(self, row: pd.Series, sector_rank: float, hist_freq: float) -> float:
        """综合评分：分数越高表示当前冲击涨停的条件越强"""
        score = 0.0

        # 1. 距涨停空间（越近越好）
        distance = row["distance_to_limit_pct"]
        if distance <= 0.5:
            score += 40
        elif distance <= 2.0:
            score += 30
        elif distance <= 4.0:
            score += 18
        elif distance <= 7.0:
            score += 8
        else:
            score += max(0, 10 - distance)

        # 2. 量比
        vr = row.get("volume_ratio", 0)
        if vr >= 10:
            score += 20
        elif vr >= 5:
            score += 15
        elif vr >= 2:
            score += 8
        elif vr >= 1:
            score += 3

        # 3. 涨速
        speed = row.get("rise_speed", 0)
        score += min(max(speed * 2, 0), 10)

        # 4. 换手率（适中活跃）
        tr = row.get("turnover_rate", 0)
        if 3 <= tr <= 15:
            score += 5
        elif tr > 15:
            score += 2

        # 5. 板块排名
        if not pd.isna(sector_rank):
            if sector_rank <= 5:
                score += 10
            elif sector_rank <= 15:
                score += 6
            elif sector_rank <= 30:
                score += 3

        # 6. 历史涨停频次（股性）
        score += hist_freq * 10

        # 7. 流通市值（小盘更易拉涨停）
        fcap = row.get("float_market_cap", 0)
        if 0 < fcap <= 50_0000_0000:
            score += 6
        elif fcap <= 150_0000_0000:
            score += 3

        # 8. 5 分钟涨跌
        change_5 = row.get("change_5min", 0)
        score += min(max(change_5 * 0.8, 0), 8)

        # 9. 盘口买卖比
        bar = row.get("bid_ask_ratio", 1.0)
        if bar >= 3:
            score += 8
        elif bar >= 1.5:
            score += 4

        return round(score, 2)

    def run(self) -> pd.DataFrame:
        """主流程"""
        spot = self.get_stock_list()
        logger.info(f"共获取 {len(spot)} 只 A 股实时行情")

        spot["limit_pct"] = spot.apply(
            lambda r: self.get_limit_pct(r["code"], r.get("name", "")), axis=1
        )
        spot["distance_to_limit_pct"] = (
            spot["limit_pct"] - spot["change_pct"]
        ).clip(lower=0)

        # 候选：大涨、放量、快速拉升
        candidate = spot[
            (spot["change_pct"] >= spot["limit_pct"] * 0.5)
            | (spot["volume_ratio"] >= 3)
            | (spot["rise_speed"] >= 0.5)
        ].copy()
        logger.info(f"候选股票数量：{len(candidate)}")

        # 盘口买卖比
        logger.info("正在获取候选股票盘口数据...")
        candidate["bid_ask_ratio"] = candidate["code"].apply(self.compute_bid_ask_ratio)

        # 行业与历史数据（完整模式）
        if not self.fast_mode:
            if self.demo_mode:
                # Demo 模式下，从模拟数据直接建立行业映射与板块排名
                self.sector_cache = candidate.set_index("code")["sector"].to_dict()
                sector_avg = (
                    spot.groupby("sector")["change_pct"].mean().reset_index()
                )
                sector_avg["sector_rank"] = sector_avg["change_pct"].rank(ascending=False)
                self.sector_rank_map = sector_avg.set_index("sector")["sector_rank"].to_dict()
            else:
                self.build_sector_mapping(candidate["code"].tolist())

        results: List[StockScore] = []
        logger.info("正在计算综合评分...")
        for _, row in candidate.iterrows():
            code = row["code"]
            try:
                sector = self.sector_cache.get(code, "") if not self.fast_mode else ""
                sector_rank = self.sector_rank_map.get(sector, np.nan)
                hist_freq = (
                    0.0
                    if self.fast_mode
                    else self.fetch_historical_limit_freq(code)
                )
                score = self.compute_score(row, sector_rank, hist_freq)

                results.append(
                    StockScore(
                        code=code,
                        name=row.get("name", ""),
                        latest_price=row["latest_price"],
                        pre_close=row["pre_close"],
                        change_pct=row["change_pct"],
                        limit_pct=row["limit_pct"],
                        distance_to_limit_pct=row["distance_to_limit_pct"],
                        volume_ratio=row.get("volume_ratio", 0),
                        turnover=row.get("turnover", 0),
                        bid_ask_ratio=row.get("bid_ask_ratio", 1.0),
                        market_cap=row.get("float_market_cap", row.get("market_cap", 0)),
                        sector=sector,
                        sector_rank=int(sector_rank) if not pd.isna(sector_rank) else 999,
                        historical_limit_freq=round(hist_freq, 3),
                        score=score,
                    )
                )
            except Exception as e:
                logger.debug(f"处理 {code} 时出错: {e}")
                continue

        if not results:
            logger.warning("没有计算出有效评分结果")
            return pd.DataFrame()

        result_df = pd.DataFrame([r.__dict__ for r in results])
        result_df = result_df.sort_values(by="score", ascending=False).head(self.top_n)
        return result_df.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A 股开盘涨停可能性检测与排序工具"
    )
    parser.add_argument(
        "top_n", nargs="?", type=int, default=30, help="显示前 N 只股票（默认 30）"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--fast", action="store_true", default=True, help="快速模式（默认），仅使用实时行情"
    )
    group.add_argument(
        "--full", action="store_true", default=False, help="完整模式，包含板块与历史涨停频次"
    )
    parser.add_argument(
        "--demo", action="store_true", default=False, help="使用模拟数据验证程序逻辑（无需网络）"
    )
    return parser.parse_args()


def main():
    print("=" * 70)
    print("A 股开盘涨停可能性检测与排序工具")
    print("=" * 70)
    print("免责声明：本工具仅供技术研究，不构成投资建议。股市有风险，入市需谨慎。")
    print("=" * 70)

    args = parse_args()
    fast_mode = not args.full  # --full 时关闭快速模式

    detector = LimitUpDetector(
        top_n=args.top_n, fast_mode=fast_mode, demo_mode=args.demo
    )
    start = time.time()
    try:
        df = detector.run()
    except Exception as e:
        logger.error(f"运行失败: {e}")
        print(
            "\n网络或数据源异常。若无法访问东方财富接口，可尝试使用模拟数据验证程序逻辑："
        )
        print("    python main.py 30 --demo")
        return
    elapsed = time.time() - start

    if df.empty:
        print("未获取到有效结果，请检查网络或 akshare 版本。")
        return

    mode_str = "快速模式" if fast_mode else "完整模式"
    if args.demo:
        mode_str += " [DEMO 模拟数据]"
    print(
        f"\n[{mode_str}] 计算完成，耗时 {elapsed:.1f} 秒。"
        f"以下为涨停概率综合评分前 {len(df)} 名：\n"
    )
    display_cols = [
        "code",
        "name",
        "change_pct",
        "limit_pct",
        "distance_to_limit_pct",
        "volume_ratio",
        "bid_ask_ratio",
        "sector",
        "sector_rank",
        "historical_limit_freq",
        "score",
    ]
    print(df[display_cols].to_string(index=True))

    out_path = f"/workspace/limit_up_rank_{detector.trade_date}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存至：{out_path}")


if __name__ == "__main__":
    main()
