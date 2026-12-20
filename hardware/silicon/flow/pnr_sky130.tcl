# OpenROAD place and route of esfa_core on SKY130 HD (platform files from
# OpenROAD-flow-scripts platforms/sky130hd). Produces a routed DEF, the
# post-route netlist (with CTS buffers, resizer/hold buffers, tap/fill cells),
# an OpenRCX SPEF and timing/area reports.
# env: PLAT, SC_LIB, OUT_DIR, CLK_PERIOD_NS, CORE_UTIL, SIL_DIR
set plat $::env(PLAT)
set out  $::env(OUT_DIR)
set util $::env(CORE_UTIL)
set ::env(TAP_CELL_NAME) sky130_fd_sc_hd__tapvpwrvgnd_1

proc rpt {file body} {
    sta::redirect_file_begin $file
    uplevel 1 $body
    sta::redirect_file_end
}

read_lef $plat/lef/sky130_fd_sc_hd.tlef
read_lef $plat/lef/sky130_fd_sc_hd_merged.lef
read_liberty $::env(SC_LIB)
read_verilog $out/esfa_core_synth.v
link_design esfa_core
read_sdc $::env(SIL_DIR)/flow/constraints.sdc
source $plat/setRC.tcl

set_dont_use [get_lib_cells {*probe* *lpflow* *clkdlybuf* *dlygate*}]

# ---------------------------------------------------------------- floorplan
initialize_floorplan -utilization $util -aspect_ratio 1.0 -core_space 5 -site unithd
source $plat/make_tracks.tcl
place_pins -hor_layers met3 -ver_layers met2 -min_distance 2
source $plat/tapcell.tcl
source $::env(SIL_DIR)/flow/pdn_core.tcl
pdngen

# ---------------------------------------------------------------- placement
global_placement -density [expr min(0.9, $util / 100.0 + 0.2)] -pad_left 1 -pad_right 1
estimate_parasitics -placement
repair_design
repair_tie_fanout sky130_fd_sc_hd__conb_1/HI
repair_tie_fanout sky130_fd_sc_hd__conb_1/LO
detailed_placement
check_placement -verbose

# ---------------------------------------------------------------- CTS
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 \
    -buf_list {sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8} \
    -sink_clustering_enable -balance_levels
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_clock_nets
detailed_placement
rpt $out/cts_pre_repair.rpt { report_wns; report_tns; report_worst_slack -min }
repair_timing -setup
repair_timing -hold -slack_margin 0.05
detailed_placement
check_placement -verbose
rpt $out/cts_timing.rpt {
    report_checks -path_delay min_max -format full_clock_expanded
    report_wns; report_tns; report_worst_slack -min
}

# ---------------------------------------------------------------- routing
set_routing_layers -signal met1-met5 -clock met3-met5
set_global_routing_layer_adjustment met1-met5 0.2
global_route -guide_file $out/route.guide -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
rpt $out/grt_timing.rpt { report_wns; report_tns; report_worst_slack -min }
write_db $out/grt.odb
write_verilog $out/esfa_core_grt.v
set_thread_count [exec nproc]
detailed_route -guide $out/route.guide -output_drc $out/drc.rpt \
    -bottom_routing_layer met1 -top_routing_layer met5 -verbose 0
filler_placement {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}

# ---------------------------------------------------------------- extraction / sign-off reports
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $plat/rcx_patterns.rules
write_spef $out/esfa_core.spef
read_spef $out/esfa_core.spef
write_def $out/esfa_core_final.def
write_verilog $out/esfa_core_final.v

rpt $out/final_setup.rpt { report_checks -path_delay max -group_count 5 -format full_clock_expanded }
rpt $out/final_hold.rpt  { report_checks -path_delay min -group_count 5 -format full_clock_expanded }
rpt $out/final_wslack.rpt {
    report_wns; report_tns
    report_worst_slack -max
    report_worst_slack -min
}
rpt $out/final_area.rpt { report_design_area }
rpt $out/final_power_vectorless.rpt { report_power }
puts "DONE_PNR"
exit
