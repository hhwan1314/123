#!/usr/bin/env python3
"""乙苯脱氢反应器选型与初步设计程序。

该程序针对乙苯催化脱氢制苯乙烯工艺，根据生产规模、操作条件和技术要求，
对常见反应器型式（绝热固定床、径向流绝热、等温列管、流化床）进行选型
排序，并给出催化剂用量、反应器尺寸、能耗等初步设计结果。

结果适用于化工设计大赛方案阶段和教学演示，详细工程设计仍需结合催化剂
厂商数据、动力学实验、流体力学模拟和机械设计标准校核。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite, pi, sqrt
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ProcessConditions:
    """乙苯脱氢工艺条件。"""

    feed_rate_ton_year: float
    ethylbenzene_purity: float
    steam_ratio: float
    inlet_temp_c: float
    inlet_pressure_bar: float
    outlet_pressure_bar: float
    target_conversion: float
    styrene_selectivity: float
    operation_hours_year: float = 8000


@dataclass(frozen=True)
class ReactorType:
    """反应器类型及其特性参数。"""

    name: str
    capacity_range_ton_year: Tuple[float, float]
    conversion_range: Tuple[float, float]
    temp_range_c: Tuple[float, float]
    pressure_range_bar: Tuple[float, float]
    typical_steam_ratio: Tuple[float, float]
    catalyst_type: str
    space_velocity_h1: Tuple[float, float]
    pressure_drop_bar: Tuple[float, float]
    investment_index: Tuple[float, float]
    energy_consumption_index: Tuple[float, float]
    advantages: str
    disadvantages: str
    typical_applications: str


REACTOR_DATABASE: Dict[str, ReactorType] = {
    "axial_adiabatic": ReactorType(
        name="轴向绝热固定床反应器",
        capacity_range_ton_year=(1000, 200000),
        conversion_range=(0.35, 0.50),
        temp_range_c=(540, 640),
        pressure_range_bar=(0.3, 1.5),
        typical_steam_ratio=(1.0, 2.0),
        catalyst_type="铁系催化剂（Fe-K-Cr）",
        space_velocity_h1=(0.3, 0.8),
        pressure_drop_bar=(0.1, 0.3),
        investment_index=(0.6, 0.9),
        energy_consumption_index=(1.2, 1.8),
        advantages="结构简单，投资低，操作方便，催化剂装填量大，单台处理能力中等。",
        disadvantages="单段转化率受热力学限制，床层压降较大，需要多段串联+中间加热，能耗较高。",
        typical_applications="中小型苯乙烯装置，老式装置改造，单段或两段绝热流程。",
    ),
    "radial_adiabatic": ReactorType(
        name="径向流绝热固定床反应器",
        capacity_range_ton_year=(50000, 1000000),
        conversion_range=(0.60, 0.75),
        temp_range_c=(560, 650),
        pressure_range_bar=(0.2, 1.0),
        typical_steam_ratio=(0.8, 1.5),
        catalyst_type="铁系催化剂（Fe-K-Ce-Mo）",
        space_velocity_h1=(0.4, 1.0),
        pressure_drop_bar=(0.02, 0.08),
        investment_index=(1.0, 1.5),
        energy_consumption_index=(0.8, 1.2),
        advantages="床层薄、压降小，可在低压下操作提高平衡转化率，空速大处理能力强，适合大型化。",
        disadvantages="结构复杂，制造难度大，投资较高，催化剂装填要求高。",
        typical_applications="大型苯乙烯装置（20万吨/年以上），Lummus/UOP/Fina/Badger等主流工艺。",
    ),
    "isothermal_tubular": ReactorType(
        name="等温列管式反应器",
        capacity_range_ton_year=(2000, 100000),
        conversion_range=(0.55, 0.70),
        temp_range_c=(550, 630),
        pressure_range_bar=(0.5, 1.5),
        typical_steam_ratio=(0.5, 1.0),
        catalyst_type="铁系催化剂（低水比型）",
        space_velocity_h1=(0.3, 0.6),
        pressure_drop_bar=(0.2, 0.5),
        investment_index=(1.5, 2.5),
        energy_consumption_index=(0.5, 0.8),
        advantages="温度可控接近等温，转化率高，水比低节能，副反应少选择性高。",
        disadvantages="结构最复杂，投资最高，单台能力有限，管间加热介质要求高，大型化困难。",
        typical_applications="中小型高附加值装置，对能耗要求严格的场合，与绝热式组合。",
    ),
    "fluidized_bed": ReactorType(
        name="流化床反应器",
        capacity_range_ton_year=(10000, 500000),
        conversion_range=(0.65, 0.80),
        temp_range_c=(540, 620),
        pressure_range_bar=(0.5, 2.0),
        typical_steam_ratio=(0.3, 0.8),
        catalyst_type="高耐磨铁系催化剂或铬-铝催化剂",
        space_velocity_h1=(1.0, 3.0),
        pressure_drop_bar=(0.3, 0.8),
        investment_index=(1.2, 2.0),
        energy_consumption_index=(0.4, 0.7),
        advantages="温度均匀接近等温，转化率高，水比很低，催化剂可连续再生，传热好。",
        disadvantages="催化剂磨损大需耐磨型，设备磨损严重，操作复杂，放大难度大。",
        typical_applications="中大型装置，新工艺开发，如Lummus的SMART工艺或催化蒸馏耦合。",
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


def _fraction(prompt: str, default: float | None = None) -> float:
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
        if 0 < value < 1 and isfinite(value):
            return value
        print("请输入 0~1 之间的数字。")


def read_conditions() -> ProcessConditions:
    print("\n=== 乙苯脱氢工艺条件输入 ===")
    print("请按提示输入工艺参数，括号内为默认值。\n")
    return ProcessConditions(
        feed_rate_ton_year=_positive("乙苯进料量（吨/年）", 100000),
        ethylbenzene_purity=_fraction("乙苯原料纯度（摩尔分数）", 0.995),
        steam_ratio=_positive("水蒸气/乙苯质量比（水比）", 1.2),
        inlet_temp_c=_positive("反应器入口温度（℃）", 620),
        inlet_pressure_bar=_positive("反应器入口压力（bar，绝压）", 0.6),
        outlet_pressure_bar=_positive("反应器出口压力（bar，绝压）", 0.4),
        target_conversion=_fraction("目标乙苯转化率", 0.65),
        styrene_selectivity=_fraction("苯乙烯选择性", 0.93),
        operation_hours_year=_positive("年操作小时数", 8000),
    )


@dataclass
class MassBalance:
    """物料衡算结果。"""

    eb_feed_mol_s: float
    styrene_prod_mol_s: float
    styrene_prod_ton_year: float
    h2_prod_mol_s: float
    benzene_byproduct_mol_s: float
    toluene_byproduct_mol_s: float
    steam_mol_s: float
    total_inlet_mol_s: float
    total_outlet_mol_s: float


def ethylbenzene_molar_mass() -> float:
    return 0.10617


def styrene_molar_mass() -> float:
    return 0.10415


def steam_molar_mass() -> float:
    return 0.018015


def calculate_mass_balance(cond: ProcessConditions) -> MassBalance:
    eb_mass_flow = cond.feed_rate_ton_year * 1000 / cond.operation_hours_year / 3600
    eb_mol_s = eb_mass_flow / ethylbenzene_molar_mass() * cond.ethylbenzene_purity

    reacted_eb = eb_mol_s * cond.target_conversion
    styrene_mol_s = reacted_eb * cond.styrene_selectivity
    h2_mol_s = styrene_mol_s

    byproducts = reacted_eb * (1 - cond.styrene_selectivity)
    benzene_mol_s = byproducts * 0.6
    toluene_mol_s = byproducts * 0.4

    steam_mass = eb_mass_flow * cond.steam_ratio
    steam_mol_s = steam_mass / steam_molar_mass()

    styrene_ton_year = styrene_mol_s * styrene_molar_mass() * 3600 * cond.operation_hours_year / 1000

    total_inlet = eb_mol_s + steam_mol_s
    total_outlet = (
        eb_mol_s * (1 - cond.target_conversion)
        + styrene_mol_s
        + h2_mol_s
        + benzene_mol_s
        + toluene_mol_s
        + steam_mol_s
    )

    return MassBalance(
        eb_feed_mol_s=eb_mol_s,
        styrene_prod_mol_s=styrene_mol_s,
        styrene_prod_ton_year=styrene_ton_year,
        h2_prod_mol_s=h2_mol_s,
        benzene_byproduct_mol_s=benzene_mol_s,
        toluene_byproduct_mol_s=toluene_mol_s,
        steam_mol_s=steam_mol_s,
        total_inlet_mol_s=total_inlet,
        total_outlet_mol_s=total_outlet,
    )


@dataclass
class ReactorDesign:
    """反应器设计结果。"""

    reactor_type: ReactorType
    catalyst_mass_ton: float
    catalyst_volume_m3: float
    reactor_diameter_m: float
    reactor_length_m: float
    bed_height_m: float
    number_of_tubes: int
    tube_diameter_mm: float
    estimated_pressure_drop_bar: float
    heat_duty_mw: float
    number_of_reactors: int
    suitability_score: float
    recommendation_level: str
    remarks: List[str] = field(default_factory=list)


CATALYST_BULK_DENSITY = 1300
TUBE_DIAMETER_MM = 100
REACTION_ENTHALPY_KJ_MOL = 124
EB_LIQUID_DENSITY = 867


def calculate_reactor_design(
    cond: ProcessConditions,
    mb: MassBalance,
    reactor: ReactorType,
) -> ReactorDesign:
    sv_low, sv_high = reactor.space_velocity_h1
    sv_avg = (sv_low + sv_high) / 2

    eb_mass_flow_kg_h = mb.eb_feed_mol_s * ethylbenzene_molar_mass() * 3600
    eb_liquid_vol_m3_h = eb_mass_flow_kg_h / EB_LIQUID_DENSITY

    catalyst_volume = eb_liquid_vol_m3_h / sv_avg
    catalyst_mass = catalyst_volume * CATALYST_BULK_DENSITY / 1000

    p_in = cond.inlet_pressure_bar
    p_out = cond.outlet_pressure_bar
    dp_typical_low, dp_typical_high = reactor.pressure_drop_bar
    estimated_dp = (dp_typical_low + dp_typical_high) / 2

    heat_duty_kw = mb.eb_feed_mol_s * cond.target_conversion * REACTION_ENTHALPY_KJ_MOL
    heat_duty_mw = heat_duty_kw / 1000

    number_of_reactors = 1
    if reactor.name.startswith("径向流"):
        if mb.styrene_prod_ton_year > 300000:
            number_of_reactors = 2
        bed_height = catalyst_volume ** (1 / 3) * 1.5
        diameter = sqrt(catalyst_volume / bed_height * 4 / pi) * 1.3
        length = bed_height * 1.2
    elif reactor.name.startswith("等温列管"):
        tube_radius_m = TUBE_DIAMETER_MM / 2 / 1000
        tube_area = pi * tube_radius_m ** 2
        single_tube_vol = tube_area * 6
        number_of_tubes = int(catalyst_volume / single_tube_vol) + 1
        diameter = sqrt(number_of_tubes * tube_area * 3 / pi) * 1.5
        length = 7.0
        bed_height = 6.0
    elif reactor.name.startswith("流化床"):
        diameter = sqrt(catalyst_volume * 2 / 10 * 4 / pi)
        length = 15.0
        bed_height = 8.0
        number_of_tubes = 0
    else:
        if mb.styrene_prod_ton_year > 100000:
            number_of_reactors = 2
        l_d_ratio = 2.5
        diameter = (catalyst_volume * 4 / pi / l_d_ratio) ** (1 / 3)
        length = diameter * l_d_ratio
        bed_height = diameter * l_d_ratio

    if not reactor.name.startswith("等温列管"):
        number_of_tubes = 0

    remarks: List[str] = []
    suitability = 100.0

    cap_low, cap_high = reactor.capacity_range_ton_year
    if mb.styrene_prod_ton_year < cap_low:
        suitability -= 20
        remarks.append("产能偏小，单位投资偏高")
    if mb.styrene_prod_ton_year > cap_high:
        suitability -= 15
        remarks.append("产能偏大，可能需要多台并联")

    conv_low, conv_high = reactor.conversion_range
    if cond.target_conversion < conv_low:
        suitability -= 10
        remarks.append("目标转化率低于该型典型范围，未充分发挥性能")
    if cond.target_conversion > conv_high:
        suitability -= 25
        remarks.append("目标转化率高于该型典型上限，需多段串联或改进工艺")

    t_low, t_high = reactor.temp_range_c
    if cond.inlet_temp_c < t_low:
        suitability -= 10
        remarks.append("入口温度偏低，反应速率可能不足")
    if cond.inlet_temp_c > t_high:
        suitability -= 15
        remarks.append("入口温度偏高，催化剂寿命可能缩短")

    p_low, p_high = reactor.pressure_range_bar
    if cond.inlet_pressure_bar < p_low or cond.outlet_pressure_bar < p_low:
        suitability -= 5
        remarks.append("操作压力略低，对设备真空密封性要求高")
    if cond.inlet_pressure_bar > p_high:
        suitability -= 15
        remarks.append("操作压力偏高，不利于平衡转化率")

    sr_low, sr_high = reactor.typical_steam_ratio
    if cond.steam_ratio < sr_low:
        suitability -= 10
        remarks.append("水比低于推荐范围，催化剂结焦风险增加")
    if cond.steam_ratio > sr_high:
        suitability -= 8
        remarks.append("水比高于推荐范围，能耗偏高")

    if estimated_dp > (p_in - p_out) * 0.8:
        suitability -= 10
        remarks.append("估算压降与允许压降接近，需详细流体力学计算")

    if suitability >= 85:
        level = "强烈推荐"
    elif suitability >= 70:
        level = "推荐"
    elif suitability >= 55:
        level = "可选"
    else:
        level = "不推荐"

    return ReactorDesign(
        reactor_type=reactor,
        catalyst_mass_ton=catalyst_mass * number_of_reactors,
        catalyst_volume_m3=catalyst_volume * number_of_reactors,
        reactor_diameter_m=round(diameter, 2),
        reactor_length_m=round(length, 2),
        bed_height_m=round(bed_height, 2),
        number_of_tubes=number_of_tubes,
        tube_diameter_mm=TUBE_DIAMETER_MM if number_of_tubes > 0 else 0,
        estimated_pressure_drop_bar=round(estimated_dp, 3),
        heat_duty_mw=round(heat_duty_mw, 2),
        number_of_reactors=number_of_reactors,
        suitability_score=round(suitability, 1),
        recommendation_level=level,
        remarks=remarks,
    )


def select_reactors(cond: ProcessConditions, mb: MassBalance) -> List[ReactorDesign]:
    designs: List[ReactorDesign] = []
    for reactor in REACTOR_DATABASE.values():
        design = calculate_reactor_design(cond, mb, reactor)
        designs.append(design)
    designs.sort(key=lambda d: d.suitability_score, reverse=True)
    return designs


def print_mass_balance(cond: ProcessConditions, mb: MassBalance) -> None:
    print("\n" + "=" * 60)
    print("                物料衡算结果")
    print("=" * 60)
    print(f"  乙苯进料量:          {cond.feed_rate_ton_year:>10.0f} 吨/年")
    print(f"  乙苯进料摩尔流量:    {mb.eb_feed_mol_s:>10.3f} mol/s")
    print(f"  水蒸气摩尔流量:      {mb.steam_mol_s:>10.3f} mol/s")
    print(f"  总进料摩尔流量:      {mb.total_inlet_mol_s:>10.3f} mol/s")
    print("-" * 60)
    print(f"  目标转化率:          {cond.target_conversion*100:>10.2f} %")
    print(f"  苯乙烯选择性:        {cond.styrene_selectivity*100:>10.2f} %")
    print(f"  苯乙烯产量:          {mb.styrene_prod_ton_year:>10.1f} 吨/年")
    print(f"  苯乙烯摩尔流量:      {mb.styrene_prod_mol_s:>10.3f} mol/s")
    print(f"  氢气产量:            {mb.h2_prod_mol_s:>10.3f} mol/s")
    print(f"  苯副产物:            {mb.benzene_byproduct_mol_s:>10.4f} mol/s")
    print(f"  甲苯副产物:          {mb.toluene_byproduct_mol_s:>10.4f} mol/s")
    print(f"  总出料摩尔流量:      {mb.total_outlet_mol_s:>10.3f} mol/s")


def print_reactor_comparison(designs: List[ReactorDesign]) -> None:
    print("\n" + "=" * 80)
    print("                     反应器选型综合排序")
    print("=" * 80)
    print(f"{'排名':<4}{'反应器类型':<22}{'适宜度':<8}{'推荐等级':<10}{'催化剂量(t)':<12}{'台数':<6}")
    print("-" * 80)
    for i, d in enumerate(designs, 1):
        print(
            f"{i:<4}{d.reactor_type.name:<22}{d.suitability_score:>6.1f}  "
            f"{d.recommendation_level:<10}{d.catalyst_mass_ton:>10.1f}  {d.number_of_reactors:>4}"
        )


def print_detailed_design(cond: ProcessConditions, mb: MassBalance, design: ReactorDesign) -> None:
    r = design.reactor_type
    print("\n" + "=" * 70)
    print(f"              【首选方案】{r.name}")
    print("=" * 70)
    print(f"\n一、反应器基本信息")
    print("-" * 70)
    print(f"  反应器类型:          {r.name}")
    print(f"  催化剂类型:          {r.catalyst_type}")
    print(f"  推荐空速范围:        {r.space_velocity_h1[0]:.2f} ~ {r.space_velocity_h1[1]:.2f} h⁻¹")
    print(f"  适宜度评分:          {design.suitability_score:.1f} / 100")
    print(f"  推荐等级:            {design.recommendation_level}")

    print(f"\n二、催化剂与反应器尺寸")
    print("-" * 70)
    print(f"  反应器台数:          {design.number_of_reactors} 台")
    print(f"  催化剂总装填量:      {design.catalyst_mass_ton:.2f} 吨")
    print(f"  催化剂总体积:        {design.catalyst_volume_m3:.2f} m³")
    print(f"  单台反应器直径:      {design.reactor_diameter_m:.2f} m")
    print(f"  单台反应器高度:      {design.reactor_length_m:.2f} m")
    print(f"  床层高度:            {design.bed_height_m:.2f} m")
    if design.number_of_tubes > 0:
        print(f"  列管数量:            {design.number_of_tubes} 根")
        print(f"  列管内径:            {design.tube_diameter_mm} mm")

    print(f"\n三、操作与能耗")
    print("-" * 70)
    print(f"  入口温度:            {cond.inlet_temp_c:.1f} ℃")
    print(f"  入口压力:            {cond.inlet_pressure_bar:.3f} bar（绝压）")
    print(f"  出口压力:            {cond.outlet_pressure_bar:.3f} bar（绝压）")
    print(f"  估算床层压降:        {design.estimated_pressure_drop_bar:.3f} bar")
    print(f"  水比（蒸汽/乙苯）:   {cond.steam_ratio:.2f} wt/wt")
    print(f"  反应热负荷:          {design.heat_duty_mw:.2f} MW")
    print(f"  （强吸热反应，需外界供热或原料预热）")

    print(f"\n四、技术特点")
    print("-" * 70)
    print(f"  主要优点:")
    print(f"    {r.advantages}")
    print(f"  主要缺点:")
    print(f"    {r.disadvantages}")
    print(f"  典型应用:")
    print(f"    {r.typical_applications}")

    if design.remarks:
        print(f"\n五、注意事项")
        print("-" * 70)
        for remark in design.remarks:
            print(f"  • {remark}")

    print(f"\n六、流程建议")
    print("-" * 70)
    if r.name.startswith("径向流"):
        print("  建议采用两段径向流绝热反应器+中间再热流程，")
        print("  乙苯与水蒸气混合后预热至~620℃进入一段，")
        print("  一段出口约560℃经中间换热器/加热炉再热至620℃进入二段，")
        print("  二段出口约580℃送去分离工段。")
    elif r.name.startswith("轴向绝热"):
        print("  建议采用2~3段轴向绝热固定床+中间加热流程，")
        print("  每段转化率~40%，总转化率可达60~65%。")
    elif r.name.startswith("等温列管"):
        print("  建议采用熔盐或烟道气管间加热，维持等温操作，")
        print("  单段转化率可达60~70%，水比可低至0.6~0.8。")
    else:
        print("  建议采用流化床反应器，催化剂连续再生，")
        print("  水比低，能耗省，但需解决催化剂磨损问题。")


def print_alternative_schemes(designs: List[ReactorDesign]) -> None:
    print("\n" + "=" * 70)
    print("                 备选方案简介")
    print("=" * 70)
    for i, d in enumerate(designs[1:], 2):
        r = d.reactor_type
        print(f"\n  方案 {i}: {r.name}")
        print(f"    适宜度: {d.suitability_score:.1f}  推荐等级: {d.recommendation_level}")
        print(f"    催化剂量: {d.catalyst_mass_ton:.1f} t  台数: {d.number_of_reactors}")
        print(f"    特点: {r.advantages[:60]}...")


def print_technical_appendix(cond: ProcessConditions, mb: MassBalance) -> None:
    print("\n" + "=" * 70)
    print("                     技术附录")
    print("=" * 70)
    print("\n1. 主反应方程式:")
    print("   C6H5-C2H5  ⇌  C6H5-CH=CH2  +  H2  ΔH = +124 kJ/mol")
    print("\n2. 主要副反应:")
    print("   C6H5-C2H5  →  C6H6  +  C2H4")
    print("   C6H5-C2H5 + H2  →  C6H5-CH3  +  CH4")
    print("\n3. 催化剂参考:")
    print("   常用铁系催化剂：Fe2O3-K2O-Cr2O3/CeO2-MoO3")
    print("   催化剂寿命：约 2 年（需定期再生）")
    print("   颗粒：圆柱/球形，粒径 3~6 mm")
    print("   堆积密度：约 1300 kg/m³")
    print("\n4. 热力学与动力学说明:")
    print("   • 强吸热可逆反应，高温低压有利")
    print("   • 600℃、1bar下平衡转化率约 70%")
    print("   • 工业反应器空速 0.3~1.0 h⁻¹（液空速）")
    print("   • 本程序采用简化模型，用于方案估算")
    print("\n5. 安全与环保:")
    print("   • 苯乙烯易燃易爆，注意静电和氮气保护")
    print("   • 装置需设置紧急停车和火炬系统")
    print("   • 含苯、甲苯尾气需RTO焚烧或回收")


def demo() -> None:
    """运行一个10万吨/年苯乙烯装置示例。"""
    cond = ProcessConditions(
        feed_rate_ton_year=170000,
        ethylbenzene_purity=0.995,
        steam_ratio=1.2,
        inlet_temp_c=620,
        inlet_pressure_bar=0.6,
        outlet_pressure_bar=0.4,
        target_conversion=0.65,
        styrene_selectivity=0.93,
        operation_hours_year=8000,
    )
    mb = calculate_mass_balance(cond)
    designs = select_reactors(cond, mb)

    print("乙苯脱氢反应器选型程序 —— 示例工况")
    print("（10万吨/年苯乙烯装置，两段绝热径向流典型工艺）")
    print_mass_balance(cond, mb)
    print_reactor_comparison(designs)
    print_detailed_design(cond, mb, designs[0])
    print_alternative_schemes(designs)
    print_technical_appendix(cond, mb)


def main() -> None:
    print("=" * 60)
    print("          乙苯脱氢反应器选型与初步设计程序")
    print("=" * 60)
    print()
    print("本程序用于化工设计大赛方案阶段的乙苯脱氢制苯乙烯")
    print("反应器选型与初步设计，支持四种典型反应器型式：")
    print("  1. 轴向绝热固定床")
    print("  2. 径向流绝热固定床")
    print("  3. 等温列管式反应器")
    print("  4. 流化床反应器")
    print()
    print("程序将输出物料衡算、选型排序、详细设计参数和技术附录。")
    print()

    mode = input("输入 d 使用示例工况；输入其他进入交互式设计 [d]: ").strip().lower() or "d"
    if mode == "d":
        demo()
        return

    cond = read_conditions()
    mb = calculate_mass_balance(cond)
    designs = select_reactors(cond, mb)

    print_mass_balance(cond, mb)
    print_reactor_comparison(designs)
    print_detailed_design(cond, mb, designs[0])
    print_alternative_schemes(designs)
    print_technical_appendix(cond, mb)


if __name__ == "__main__":
    main()
