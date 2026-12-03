import argparse
from pathlib import Path

import xpress as xp
import pandas as pd
import numpy as np

# ==========================================
# 1. IMPORT DATA
# ==========================================

prob = xp.problem(name="Tier1")

parser = argparse.ArgumentParser(description="Run the Tier 1 model and export financial results.")
parser.add_argument("input_file", nargs="?", type=Path,
                    default=Path("surplus_deficit_with_after_imputation.xlsx"))
args = parser.parse_args()
raw_data_df = pd.read_excel(args.input_file)

number_days = len(raw_data_df)

# IMPORTANT:
# Assumption: generation and demand are daily energy (MWh).
# If the source is daily average MW, convert to MWh first.

generation = 24*raw_data_df["total_MW"].to_numpy(dtype=float)
demand = 24*raw_data_df["demand"].to_numpy(dtype=float)

market_price = raw_data_df[
    "avg_price_£_per_MWh_after_imputation"
].to_numpy(dtype=float)

surplus = np.maximum(generation - demand, 0)
deficit = np.maximum(demand - generation, 0)

# ==========================================
# 2. PARAMETERS
# ==========================================

battery_cost = 35000000/100     # GBP/MWh, assumed
hydrogen_cost = 15000000 / 20 # GBP/MW 

minimum_sell_factor = 0.80
hydrogen_price = 9.5         # GBP/kg
purchase_price = [abs(market_price[t])*2 for t in range(number_days)]          # GBP/MWh
hydrogen_yield = 55.9        # kWh/kg

battery_duration = 2         # hours
battery_efficiency = 0.90


# Capacity bounds are derived from the data
# for numerical stability, not imposed as
# arbitrary investment targets.

max_battery_MW = max(float(surplus.max()), 0)
max_hydrogen_MW = max(float(surplus.max()), 0)

# ==========================================
# 3. INVESTMENT DECISION VARIABLES
# ==========================================

battery_installation = prob.addVariable(
    name="battery_installation_MW",
    lb=0
)

hydrogen_installation = prob.addVariable(
    name="hydrogen_installation_MW",
    lb=0
)

# ==========================================
# 4. DAILY OPERATION VARIABLES
# ==========================================

def daily_variables(name):
    return [
        prob.addVariable(name=f"{name}_{t+1}", lb=0)
        for t in range(number_days)
    ]

battery_charge = daily_variables("battery_charge")
battery_discharge = daily_variables("battery_discharge")
battery_stored = daily_variables("battery_stored")


hydrogen_electricity = daily_variables("hydrogen_electricity")

electricity_sold = daily_variables("electricity_sold")
curtailment = daily_variables("curtailment")

produce_hydrogen=xp.array([prob.addVariable(vartype=xp.binary, name='produce_hydrogen_{0}'.format(i+1))
                             for i in range(number_days)]).reshape(number_days)

is_charging = [prob.addVariable(vartype=xp.binary, name=f"is_charging_{t}") for t in range(number_days)]
is_discharging = [prob.addVariable(vartype=xp.binary, name=f"is_discharging_{t}") for t in range(number_days)]

# ==========================================
# 5. ELECTRICITY DEMAND
# ==========================================
electricity_demand_lb=[
    electricity_sold[t]>= (min(minimum_sell_factor * generation[t], demand[t]))
    for t in range(number_days)
]
electricity_demand_ub=[
    electricity_sold[t]<=demand[t]
    for t in range(number_days)
]

# ==========================================
# 6. BALANCE EQUATIONS
# ==========================================

# Battery discharge reduces grid purchases.

global_balance = [
    generation[t] + battery_discharge[t]==
    hydrogen_electricity[t]+battery_charge[t]+electricity_sold[t]+curtailment[t]
    for t in range(number_days)
]


# ==========================================
# 7. BATTERY STORAGE
# ==========================================

# Battery installation in MW
# Battery energy capacity = 2 * MW

battery_energy_capacity = (
    battery_duration * battery_installation
)

# Initial SoC = 20%
initial_soc = 0.2 * battery_energy_capacity

battery_balance = [
    battery_stored[t] ==
    (
        initial_soc if t == 0
        else battery_stored[t-1]
    )
    + battery_efficiency * battery_charge[t]
    - battery_discharge[t]
    for t in range(number_days)
]

battery_minimum = [
    battery_stored[t] >=
    0.2 * battery_energy_capacity
    for t in range(number_days)
]

battery_maximum = [
    battery_stored[t] <=
    0.8 * battery_energy_capacity
    for t in range(number_days)
]
battery_discharge_min=[
    battery_discharge[t]<=battery_stored[t]
    for t in range(number_days)
]

mutual_exclusion=[
    is_charging[t] + is_discharging[t] <= 1
    for t in range(number_days)
]

battery_charge_limit = [
    battery_charge[t] <= max_battery_MW * is_charging[t]*24*0.6
    for t in range(number_days)
]

battery_discharge_limit = [
    battery_discharge[t] <= max_battery_MW * is_discharging[t]*24*0.6
    for t in range(number_days)
]
# Daily energy throughput approximation
#Probably redundant
#battery_charge_limit = [
#    battery_charge[t] <=
#    24 * battery_installation/battery_duration
#    for t in range(number_days)
#]

#battery_discharge_limit = [
#    battery_discharge[t] <=
#    24 * battery_installation/battery_duration
#    for t in range(number_days)
#]

# Prevent terminal energy being left as
# an unaccounted investment benefit

#terminal_soc = [
#    battery_stored[-1] == initial_soc
#]

# ==========================================
# 8. HYDROGEN PRODUCTION
# ==========================================

# LP relaxation: 0%-100% operation.
# Exact 20% minimum when ON needs binary
# variables, which would make this MILP.

#Look into hydrogen storage
hydrogen_capacity_limit = [
    hydrogen_electricity[t]/24 <=
    hydrogen_installation
    for t in range(number_days)
]

#hydrogen_capacity_limit_big_M=[
#    hydrogen_electricity[t]/24 <=
#        max_hydrogen_cap*produce_hydrogen[t]
#        for t in range(number_days)
#]

hydrogen_capacity_lb=[
    hydrogen_electricity[t]/24>=0.2*hydrogen_installation#-(1-produce_hydrogen[t])*max_hydrogen_cap*0.2
    for t in range(number_days)
]
# ==========================================
# 9. OBJECTIVE FUNCTION
# ==========================================

# One-time investment costs

battery_capex = (
    battery_energy_capacity * battery_cost
)

hydrogen_capex = (
    hydrogen_installation * hydrogen_cost
)

total_capex = battery_capex + hydrogen_capex

# Hydrogen revenue

hydrogen_revenue = xp.Sum(
    hydrogen_electricity[t] #This only works if we assume that the decision variables and the daily data provided are daily averages of the power produced (therefore, it is valid to multiply by 24 to convert to energy)
    * 1000 / hydrogen_yield
    * hydrogen_price
    for t in range(number_days)
)

# Electricity sales revenue

electricity_profits = xp.Sum(
    electricity_sold[t]*market_price[t]
    for t in range(number_days)
)

# Investment-case objective before subtracting a no-investment baseline

net_investment_benefit = (
    hydrogen_revenue
    + electricity_profits
    - total_capex
)

prob.setObjective(
    net_investment_benefit,
    sense=xp.maximize
)

# ==========================================
# 10. ADD CONSTRAINTS
# ==========================================

prob.addConstraint(
    electricity_demand_lb,
    electricity_demand_ub,
    global_balance,
    battery_balance,
    battery_minimum,
    battery_maximum,
    battery_discharge_min,
    mutual_exclusion,
    battery_charge_limit,
    battery_discharge_limit,
#    battery_charge_limit,
#    battery_discharge_limit,
#    terminal_soc,
    hydrogen_capacity_limit,
#    hydrogen_capacity_limit_big_M,
    hydrogen_capacity_lb
)

# ==========================================
# 11. SOLVE
# ==========================================
prob.writeProb ("vanilla","lp")
prob.solve()

from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

if prob.attributes.solstatus != 1:
    raise RuntimeError("No optimal core solution. Excel not exported.")

else:
    # --------------------------------------
    # 1. INVESTMENT DECISIONS
    # --------------------------------------

    battery_MW = prob.getSolution(battery_installation)
    battery_MWh = battery_MW * battery_duration
    hydrogen_MW = prob.getSolution(hydrogen_installation)

    battery_capex_value = battery_MWh * battery_cost
    hydrogen_capex_value = hydrogen_MW * hydrogen_cost
    total_capex_value = battery_capex_value + hydrogen_capex_value

    # --------------------------------------
    # 2. DAILY DECISION VARIABLE RESULTS
    # --------------------------------------

    dates = (
        pd.to_datetime(raw_data_df["date"])
        if "date" in raw_data_df.columns
        else pd.Series(pd.date_range(
            "2020-01-01", periods=number_days
        ))
    )

    daily = pd.DataFrame({
        "Date": dates,
        "Generation_MWh": generation,
        "Demand_MWh": demand,
        "Market_Price_GBP_MWh": market_price,
        "Initial_Surplus_MWh": surplus,
        "Initial_Deficit_MWh": deficit,

        "Electricity_sold":[
            prob.getSolution(electricity_sold[t])
            for t in range(number_days)
        ],
        "Battery_Charge_MWh": [
            prob.getSolution(battery_charge[t])
            for t in range(number_days)
        ],

        "Battery_Discharge_MWh": [
            prob.getSolution(battery_discharge[t])
            for t in range(number_days)
        ],

        "Battery_Stored_MWh": [
            prob.getSolution(battery_stored[t])
            for t in range(number_days)
        ],

        "Hydrogen_Electricity_MWh": [
            prob.getSolution(hydrogen_electricity[t])
            for t in range(number_days)
        ],

        "Electricity_Curtailed_MWh": [
            prob.getSolution(curtailment[t])
            for t in range(number_days)
        ]
    })

    # --------------------------------------
    # 3. HYDROGEN PRODUCTION AND SALES
    # --------------------------------------

    daily["Hydrogen_Produced_kg"] = (
        daily["Hydrogen_Electricity_MWh"]
        * 1000 / hydrogen_yield
    )

    # Assumption: all hydrogen produced is sold.
    # No hydrogen storage or unsold inventory.

    daily["Hydrogen_Sold_kg"] = (
        daily["Hydrogen_Produced_kg"]
    )

    daily["Hydrogen_Revenue_GBP"] = (
        daily["Hydrogen_Sold_kg"]
        * hydrogen_price
    )


def add_financials(daily, minimum_sell_factor):
    """Use the same daily sales constraints in the no-investment case."""
    daily = daily.copy()
    generation = daily["Generation_MWh"]
    demand = daily["Demand_MWh"]
    price = daily["Market_Price_GBP_MWh"]
    daily["Baseline_Electricity_Sold_MWh"] = np.where(
        price >= 0,
        np.minimum(generation, demand),
        np.minimum(minimum_sell_factor * generation, demand),
    )
    daily["Baseline_Electricity_Revenue_GBP"] = daily["Baseline_Electricity_Sold_MWh"] * price
    daily["Project_Electricity_Revenue_GBP"] = daily["Electricity_sold"] * price
    daily["Change_in_Electricity_Sales_Revenue_GBP"] = (
        daily["Project_Electricity_Revenue_GBP"] - daily["Baseline_Electricity_Revenue_GBP"]
    )
    daily["Incremental_Cashflow_GBP"] = (
        daily["Hydrogen_Revenue_GBP"] + daily["Change_in_Electricity_Sales_Revenue_GBP"]
    )
    return daily


def calculate_payback(daily, capex):
    annual = daily.groupby(daily["Date"].dt.year.rename("Year"))[
        ["Hydrogen_Revenue_GBP", "Project_Electricity_Revenue_GBP",
         "Baseline_Electricity_Revenue_GBP", "Change_in_Electricity_Sales_Revenue_GBP",
         "Incremental_Cashflow_GBP"]
    ].sum().reset_index()
    cf = annual["Incremental_Cashflow_GBP"]
    cumulative = cf.cumsum()
    annual["Cumulative_Cashflow_GBP"] = cumulative
    annual["Cumulative_Net_Cashflow_GBP"] = cumulative - capex
    first_cf = float(cf.iloc[0])
    crossings = np.flatnonzero(cumulative.to_numpy() >= capex)
    payback_year = None
    years_before = None
    cash_before = None
    payback_year_cf = None
    payback_years = None
    if capex > 0 and len(crossings):
        years_before = int(crossings[0])
        payback_year = int(annual.loc[years_before, "Year"])
        cash_before = float(cumulative.iloc[years_before - 1]) if years_before else 0.0
        payback_year_cf = float(cf.iloc[years_before])
        fraction = (capex - cash_before) / payback_year_cf
        if years_before == len(annual) - 1:
            last_date = daily["Date"].max()
            year_start = pd.Timestamp(payback_year, 1, 1)
            next_year = pd.Timestamp(payback_year + 1, 1, 1)
            fraction *= ((last_date - year_start).days + 1) / (next_year - year_start).days
        payback_years = years_before + fraction
    values = [
        ("I0", "Total upfront investment in the battery and electrolyser", capex, "GBP"),
        ("CF1", f"Incremental operating cash flow in {annual.loc[0, 'Year']}", first_cf, "GBP"),
        ("m", "Full years before payback", years_before, "years"),
        ("Sum CF1 to CFm", "Cumulative incremental cash flow before the payback year", cash_before, "GBP"),
        ("CFm+1", "Incremental operating cash flow in the payback year", payback_year_cf, "GBP"),
        ("Sum CFy", f"Total incremental operating cash flow ({annual.Year.min()}–{annual.Year.max()})", cf.sum(), "GBP"),
        ("Payback year", "First year in which cumulative cash flow recovers CAPEX",
         payback_year if payback_year is not None else ("No upfront investment" if capex == 0 else "Not reached"), "year"),
        ("Payback period", "Estimated by interpolation within the payback year",
         payback_years if capex else 0.0, "years"),
        ("Simple payback", "CAPEX divided by first-year cash flow", capex / first_cf if first_cf > 0 else None, "years"),
        ("ROI", "Net investment profit as a percentage of CAPEX", 100 * (cf.sum() - capex) / capex if capex else None, "%"),
    ]
    return annual, pd.DataFrame(values, columns=["Notation", "Definition", "Tier 1 value", "Unit"])


daily = add_financials(daily, minimum_sell_factor)
annual, payback = calculate_payback(daily, total_capex_value)
objective = float(prob.attributes.objval)
hydrogen_sales = daily["Hydrogen_Revenue_GBP"].sum()
electricity_sales = daily["Project_Electricity_Revenue_GBP"].sum()
baseline_sales = daily["Baseline_Electricity_Revenue_GBP"].sum()
incremental_cf = daily["Incremental_Cashflow_GBP"].sum()
initial_surplus = daily["Initial_Surplus_MWh"].sum()
flexible_use = daily["Battery_Charge_MWh"].sum() + daily["Hydrogen_Electricity_MWh"].sum()
summary_items = [
    ("Battery Installed Capacity", battery_MW, "MW"),
    ("Battery Energy Capacity", battery_MWh, "MWh"),
    ("Hydrogen Installed Capacity", hydrogen_MW, "MW"),
    ("Total Initial Surplus", initial_surplus, "MWh"),
    ("Total Initial Deficit", daily["Initial_Deficit_MWh"].sum(), "MWh"),
    ("Total Battery Charging", daily["Battery_Charge_MWh"].sum(), "MWh"),
    ("Total Battery Discharging", daily["Battery_Discharge_MWh"].sum(), "MWh"),
    ("Maximum Battery Stored", daily["Battery_Stored_MWh"].max(), "MWh"),
    ("Electricity Used for Hydrogen", daily["Hydrogen_Electricity_MWh"].sum(), "MWh"),
    ("Total Hydrogen Produced", daily["Hydrogen_Produced_kg"].sum(), "kg"),
    ("Total Hydrogen Sold", daily["Hydrogen_Sold_kg"].sum(), "kg"),
    ("Total Electricity Curtailed", daily["Electricity_Curtailed_MWh"].sum(), "MWh"),
    ("Battery Charging + Electrolyser Electricity", flexible_use, "MWh"),
    ("Flexible Use / Initial Surplus (proxy)", 100 * flexible_use / initial_surplus if initial_surplus > 0 else None, "%"),
    ("Battery CAPEX", battery_capex_value, "GBP"),
    ("Hydrogen CAPEX", hydrogen_capex_value, "GBP"),
    ("Total CAPEX", total_capex_value, "GBP"),
    ("Hydrogen Sales Revenue", hydrogen_sales, "GBP"),
    ("Project Electricity Sales Revenue", electricity_sales, "GBP"),
    ("Baseline Electricity Sales Revenue", baseline_sales, "GBP"),
    ("Change in Electricity Sales Revenue", electricity_sales - baseline_sales, "GBP"),
    ("Total Project Operating Revenue", hydrogen_sales + electricity_sales, "GBP"),
    ("Total Incremental Cash Flow", incremental_cf, "GBP"),
    ("Net Investment Profit", incremental_cf - total_capex_value, "GBP"),
    ("Xpress Objective Value", objective, "GBP"),
]
investment_summary = pd.DataFrame(summary_items, columns=["Metric", "Value", "Unit"])
if not np.isclose(objective, hydrogen_sales + electricity_sales - total_capex_value, rtol=1e-7, atol=0.01):
    raise ValueError("Core report does not reconcile to the Xpress objective.")

# Reuse the original core solve, re-optimise for every other hydrogen price.
sensitivity_rows = []
for price in np.arange(85, 124) / 10:
    if np.isclose(price, hydrogen_price):
        scenario_battery = battery_MW
        scenario_hydrogen = hydrogen_MW
        scenario_objective = objective
    else:
        scenario_revenue = xp.Sum(
            hydrogen_electricity[t] * 1000 / hydrogen_yield * price
            for t in range(number_days)
        )
        prob.setObjective(scenario_revenue + electricity_profits - total_capex, sense=xp.maximize)
        prob.solve()
        if prob.attributes.solstatus != 1:
            raise RuntimeError(f"No optimal solution at hydrogen price £{price:.2f}/kg.")
        scenario_battery = prob.getSolution(battery_installation)
        scenario_hydrogen = prob.getSolution(hydrogen_installation)
        scenario_objective = float(prob.attributes.objval)
    sensitivity_rows.append({
        "Hydrogen selling price (£/kg)": price,
        "Installed battery power capacity (MW)": scenario_battery,
        "Installed electrolyser capacity (MW)": scenario_hydrogen,
        "Net Investment Benefit (£ billion)": (scenario_objective - baseline_sales) / 1e9,
        "Xpress Objective (£ billion)": scenario_objective / 1e9,
    })
sensitivity_results = pd.DataFrame(sensitivity_rows)
selected = sensitivity_results.set_index("Hydrogen selling price (£/kg)", drop=False)
price_cases = pd.DataFrame({
    "Metric": selected.columns,
    "Low case": selected.loc[8.5].values,
    "Core case": selected.loc[9.5].values,
    "High case": selected.loc[12.3].values,
})

report_notes = pd.DataFrame([
    ("Baseline", "No battery or electrolyser. At non-negative prices sell min(generation, demand). At negative prices sell min(80% of generation, demand)."),
    ("Incremental cash flow", "Hydrogen revenue plus project electricity sales revenue minus baseline electricity sales revenue."),
    ("Net benefit", "Net incremental benefit deducts CAPEX and baseline electricity sales. The Xpress objective deducts CAPEX only."),
    ("Surplus proxy", "Battery charging plus electrolyser electricity includes all electricity routed to those assets. The ratio to initial surplus can exceed 100%. Actual surplus capture is not tracked separately."),
    ("Payback", "Assumes cash flow accrues evenly within each modelled year. Uses undiscounted cash flows and prorates a partial final year."),
], columns=["Topic", "Definition"])

def write_report(sheets, output_file):
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="17365D")
                cell.alignment = Alignment(horizontal="center")
            for col in ws.columns:
                width = max(len(str(cell.value or "")) for cell in col)
                ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(width + 2, 15), 72)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '#,##0.00;[Red](#,##0.00)'
                if sheet_name == "Annual Financials":
                    row[0].number_format = "0"
                elif sheet_name == "Payback and ROI" and row[0].value in ("m", "Payback year"):
                    row[2].number_format = "0"
                elif sheet_name == "Notes":
                    row[1].alignment = Alignment(wrap_text=True, vertical="top")
                    ws.row_dimensions[row[0].row].height = 46


output_file = "Tier1_Investment_ROI_BEP_Analysis_Updated.xlsx"
write_report({
    "Investment Summary": investment_summary,
    "Daily Operations": daily,
    "Annual Financials": annual,
    "Payback and ROI": payback,
    "Hydrogen Price Cases": price_cases,
    "Hydrogen Price Sweep": sensitivity_results,
    "Notes": report_notes,
}, output_file)
print(f"Report exported to {output_file}")

# Restore core hydrogen price before varying the electricity sales constraint.
prob.setObjective(net_investment_benefit, sense=xp.maximize)
selling_factor_results = []
for sell_factor in np.arange(0.5, 1, 0.05):
    prob.chgrhs(electricity_demand_lb, np.minimum(sell_factor * generation, demand).tolist())
    prob.solve()
    if prob.attributes.solstatus != 1:
        raise RuntimeError(f"No optimal solution at selling factor {sell_factor:.2f}.")
    selling_factor_results.append({
        "sell_factor": sell_factor,
        "Battery Installation MW": prob.getSolution(battery_installation),
        "Hydrogen Installation MW": prob.getSolution(hydrogen_installation),
    })
pd.DataFrame(selling_factor_results).to_excel("Selling Factor.xlsx", index=False)
