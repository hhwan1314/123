#!/usr/bin/env python3
"""乙苯脱氢反应器选型 Web 应用 — Flask 后端。"""

from eb_dehydrogenation_reactor import (
    ProcessConditions,
    MassBalance,
    ReactorType,
    ReactorDesign,
    REACTOR_DATABASE,
    calculate_mass_balance,
    calculate_reactor_design,
    select_reactors,
)

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/calculate", methods=["POST"])
def calculate():
    data = request.get_json(force=True)
    try:
        cond = ProcessConditions(
            feed_rate_ton_year=float(data["feed_rate_ton_year"]),
            ethylbenzene_purity=float(data["ethylbenzene_purity"]),
            steam_ratio=float(data["steam_ratio"]),
            inlet_temp_c=float(data["inlet_temp_c"]),
            inlet_pressure_bar=float(data["inlet_pressure_bar"]),
            outlet_pressure_bar=float(data["outlet_pressure_bar"]),
            target_conversion=float(data["target_conversion"]),
            styrene_selectivity=float(data["styrene_selectivity"]),
            operation_hours_year=float(data.get("operation_hours_year", 8000)),
        )
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"参数错误: {e}"}), 400

    mb = calculate_mass_balance(cond)
    designs = select_reactors(cond, mb)

    return jsonify({
        "mass_balance": {
            "eb_feed_ton_year": cond.feed_rate_ton_year,
            "eb_feed_mol_s": round(mb.eb_feed_mol_s, 3),
            "steam_mol_s": round(mb.steam_mol_s, 3),
            "total_inlet_mol_s": round(mb.total_inlet_mol_s, 3),
            "conversion": round(cond.target_conversion * 100, 2),
            "selectivity": round(cond.styrene_selectivity * 100, 2),
            "styrene_prod_ton_year": round(mb.styrene_prod_ton_year, 1),
            "styrene_mol_s": round(mb.styrene_prod_mol_s, 3),
            "h2_mol_s": round(mb.h2_prod_mol_s, 3),
            "benzene_mol_s": round(mb.benzene_byproduct_mol_s, 4),
            "toluene_mol_s": round(mb.toluene_byproduct_mol_s, 4),
            "total_outlet_mol_s": round(mb.total_outlet_mol_s, 3),
        },
        "designs": [
            {
                "rank": i + 1,
                "name": d.reactor_type.name,
                "score": d.suitability_score,
                "level": d.recommendation_level,
                "catalyst_mass_ton": round(d.catalyst_mass_ton, 2),
                "catalyst_volume_m3": round(d.catalyst_volume_m3, 2),
                "diameter_m": d.reactor_diameter_m,
                "length_m": d.reactor_length_m,
                "bed_height_m": d.bed_height_m,
                "num_reactors": d.number_of_reactors,
                "num_tubes": d.number_of_tubes,
                "tube_diameter_mm": d.tube_diameter_mm,
                "pressure_drop_bar": d.estimated_pressure_drop_bar,
                "heat_duty_mw": d.heat_duty_mw,
                "catalyst_type": d.reactor_type.catalyst_type,
                "sv_range": f"{d.reactor_type.space_velocity_h1[0]:.2f} ~ {d.reactor_type.space_velocity_h1[1]:.2f}",
                "advantages": d.reactor_type.advantages,
                "disadvantages": d.reactor_type.disadvantages,
                "applications": d.reactor_type.typical_applications,
                "remarks": d.remarks,
                "flow_suggestion": _get_flow_suggestion(d),
            }
            for i, d in enumerate(designs)
        ],
    })


def _get_flow_suggestion(d: ReactorDesign) -> str:
    name = d.reactor_type.name
    if name.startswith("径向流"):
        return "建议采用两段径向流绝热反应器+中间再热流程，乙苯与水蒸气混合后预热至~620℃进入一段，一段出口约560℃经中间换热器/加热炉再热至620℃进入二段。"
    if name.startswith("轴向绝热"):
        return "建议采用2~3段轴向绝热固定床+中间加热流程，每段转化率~40%，总转化率可达60~65%。"
    if name.startswith("等温列管"):
        return "建议采用熔盐或烟道气管间加热，维持等温操作，单段转化率可达60~70%，水比可低至0.6~0.8。"
    return "建议采用流化床反应器，催化剂连续再生，水比低，能耗省，但需解决催化剂磨损问题。"


if __name__ == "__main__":
    print("=" * 55)
    print("  乙苯脱氢反应器选型 Web 应用")
    print("  打开浏览器访问: http://127.0.0.1:5100")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5100, debug=True)