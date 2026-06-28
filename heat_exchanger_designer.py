#!/usr/bin/env python3
"""换热器设计与选型辅助程序。

该程序基于热负荷、LMTD 和简化传热系数经验范围，帮助完成常见换热器
（管壳式、板式、套管式、空冷器）的初步设计和选型。结果适用于方案阶段，
详细工程设计仍需结合标准、厂商数据和安全校核。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, pi
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class FluidStream:
    """工艺流体条件。"""

    name: str
    inlet_c: float
    outlet_c: float
    mass_flow_kg_s: float
    cp_kj_kg_k: float
    fouling_m2k_w: float = 0.0002

    @property
    def duty_w(self) -> float:
        """按该流股温差计算的热负荷，单位 W。"""

        return abs(self.mass_flow_kg_s * self.cp_kj_kg_k * 1000 * (self.outlet_c - self.inlet_c))


@dataclass(frozen=True)
class ExchangerType:
    """换热器类型及初设参数。"""

    name: str
    u_clean_w_m2k: Tuple[float, float]
    pressure_bar: Tuple[float, float]
    temperature_c: Tuple[float, float]
    area_m2: Tuple[float, float]
    notes: str


EXCHANGER_DATABASE: Dict[str, ExchangerType] = {
    "shell_tube": ExchangerType(
        name="管壳式换热器",
        u_clean_w_m2k=(250, 1200),
        pressure_bar=(0, 100),
        temperature_c=(-50, 450),
        area_m2=(5, 5000),
        notes="适用范围最广，耐高温高压，便于检修；占地和金属耗量较大。",
    ),
    "plate": ExchangerType(
        name="板式换热器",
        u_clean_w_m2k=(800, 5000),
        pressure_bar=(0, 25),
        temperature_c=(-20, 180),
        area_m2=(1, 1500),
        notes="传热效率高、端温差小、结构紧凑；不适合高压或含大量颗粒介质。",
    ),
    "double_pipe": ExchangerType(
        name="套管式换热器",
        u_clean_w_m2k=(150, 900),
        pressure_bar=(0, 80),
        temperature_c=(-50, 350),
        area_m2=(0.5, 100),
        notes="结构简单，适合小负荷、高压或黏性流体；大面积场景经济性较差。",
    ),
    "air_cooler": ExchangerType(
        name="空冷器",
        u_clean_w_m2k=(30, 150),
        pressure_bar=(0, 80),
        temperature_c=(-20, 350),
        area_m2=(20, 10000),
        notes="节水，适合冷却至接近环境温度以上；受气象条件影响明显。",
    ),
}


def _positive(prompt: str, default: float | None = None) -> float:
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("请输入数字。")
            continue
        if value > 0 and isfinite(value):
            return value
        print("请输入大于 0 的有限数字。")


def _number(prompt: str, default: float | None = None) -> float:
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("请输入数字。")
            continue
        if isfinite(value):
            return value
        print("请输入有限数字。")


def read_stream(name: str) -> FluidStream:
    print(f"\n请输入{name}参数")
    return FluidStream(
        name=name,
        inlet_c=_number("入口温度 ℃"),
        outlet_c=_number("出口温度 ℃"),
        mass_flow_kg_s=_positive("质量流量 kg/s"),
        cp_kj_kg_k=_positive("定压比热 kJ/(kg·K)", 4.18),
        fouling_m2k_w=_positive("污垢热阻 m²·K/W", 0.0002),
    )


def lmtd_counter_current(hot: FluidStream, cold: FluidStream) -> float:
    """计算逆流对数平均温差。"""

    dt1 = hot.inlet_c - cold.outlet_c
    dt2 = hot.outlet_c - cold.inlet_c
    if dt1 <= 0 or dt2 <= 0:
        raise ValueError("温度交叉或端温差小于等于 0，无法按简单逆流 LMTD 设计。")
    if abs(dt1 - dt2) < 1e-9:
        return dt1
    return (dt1 - dt2) / log(dt1 / dt2)


def corrected_u(clean_u: float, hot_fouling: float, cold_fouling: float, wall_resistance: float = 0.0001) -> float:
    """按污垢和管壁热阻折减总传热系数。"""

    return 1 / (1 / clean_u + hot_fouling + cold_fouling + wall_resistance)


def required_area_m2(duty_w: float, u_design: float, lmtd_c: float, correction_factor: float) -> float:
    """按 Q = U*A*F*LMTD 计算所需面积。"""

    return duty_w / (u_design * correction_factor * lmtd_c)


def choose_exchangers(
    hot: FluidStream,
    cold: FluidStream,
    pressure_bar: float,
    correction_factor: float,
) -> List[Tuple[ExchangerType, float, float, str]]:
    duty = min(hot.duty_w, cold.duty_w)
    lmtd = lmtd_counter_current(hot, cold)
    max_temp = max(hot.inlet_c, hot.outlet_c, cold.inlet_c, cold.outlet_c)
    recommendations: List[Tuple[ExchangerType, float, float, str]] = []

    for exchanger in EXCHANGER_DATABASE.values():
        clean_u = sum(exchanger.u_clean_w_m2k) / 2
        design_u = corrected_u(clean_u, hot.fouling_m2k_w, cold.fouling_m2k_w)
        area = required_area_m2(duty, design_u, lmtd, correction_factor)
        reasons: List[str] = []
        if not exchanger.pressure_bar[0] <= pressure_bar <= exchanger.pressure_bar[1]:
            reasons.append("压力超出常用范围")
        if not exchanger.temperature_c[0] <= max_temp <= exchanger.temperature_c[1]:
            reasons.append("温度超出常用范围")
        if not exchanger.area_m2[0] <= area <= exchanger.area_m2[1]:
            reasons.append("估算面积超出经济范围")
        status = "推荐" if not reasons else "谨慎/不推荐：" + "、".join(reasons)
        recommendations.append((exchanger, design_u, area, status))

    return sorted(recommendations, key=lambda item: (not item[3].startswith("推荐"), item[2]))


def print_report(hot: FluidStream, cold: FluidStream, pressure_bar: float, correction_factor: float) -> None:
    duty_hot = hot.duty_w
    duty_cold = cold.duty_w
    duty = min(duty_hot, duty_cold)
    imbalance = abs(duty_hot - duty_cold) / max(duty_hot, duty_cold) * 100
    lmtd = lmtd_counter_current(hot, cold)

    print("\n=== 换热器初步设计报告 ===")
    print(f"热侧热负荷: {duty_hot / 1000:.2f} kW")
    print(f"冷侧热负荷: {duty_cold / 1000:.2f} kW")
    print(f"设计采用热负荷: {duty / 1000:.2f} kW")
    print(f"热量不平衡: {imbalance:.2f}%")
    if imbalance > 5:
        print("提示: 热量不平衡超过 5%，建议复核流量、比热或目标温度。")
    print(f"逆流 LMTD: {lmtd:.2f} ℃")
    print(f"LMTD 修正系数 F: {correction_factor:.2f}")
    print(f"设计压力: {pressure_bar:.2f} bar")

    print("\n--- 选型排序 ---")
    for index, (exchanger, design_u, area, status) in enumerate(
        choose_exchangers(hot, cold, pressure_bar, correction_factor), start=1
    ):
        print(f"{index}. {exchanger.name}: {status}")
        print(f"   估算设计 U = {design_u:.0f} W/(m²·K), 面积 = {area:.2f} m²")
        print(f"   说明: {exchanger.notes}")


def demo() -> None:
    """运行一个水-水换热示例。"""

    hot = FluidStream("热流体", inlet_c=95, outlet_c=55, mass_flow_kg_s=2.5, cp_kj_kg_k=4.18)
    cold = FluidStream("冷流体", inlet_c=25, outlet_c=45, mass_flow_kg_s=5.0, cp_kj_kg_k=4.18)
    print_report(hot, cold, pressure_bar=10, correction_factor=0.9)


def main() -> None:
    print("换热器设计和选型程序")
    mode = input("输入 d 使用示例；输入其他内容进入交互设计 [d]: ").strip().lower() or "d"
    if mode == "d":
        demo()
        return

    hot = read_stream("热流体")
    cold = read_stream("冷流体")
    pressure_bar = _positive("\n设计压力 bar", 10)
    correction_factor = _positive("LMTD 修正系数 F（常取 0.75~1.0）", 0.9)
    if correction_factor > 1:
        raise ValueError("LMTD 修正系数 F 不应大于 1。")
    print_report(hot, cold, pressure_bar, correction_factor)


if __name__ == "__main__":
    main()
