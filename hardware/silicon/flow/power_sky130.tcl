# OpenSTA power analysis of an esfa_core netlist with switching activity from
# a gate-level simulation VCD of a real SHD inference.
# env: SC_LIB, NET, VCD, SCOPE, SIL_DIR, CLK_PERIOD_NS, SPEF (optional), RPT
read_liberty $::env(SC_LIB)
read_verilog $::env(NET)
link_design esfa_core
read_sdc $::env(SIL_DIR)/flow/constraints.sdc
if {[info exists ::env(SPEF)] && $::env(SPEF) ne ""} {
    read_spef $::env(SPEF)
    set_propagated_clock [all_clocks]
}
read_vcd -scope $::env(SCOPE) $::env(VCD)
set rpt $::env(RPT)
report_activity_annotation > $rpt.annot
report_power -digits 6 > $rpt
report_power -digits 6 -format json > $rpt.json
exit
