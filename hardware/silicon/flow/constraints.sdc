# esfa_core timing constraints (SKY130 HD).
# The weight memory is an OpenRAM sky130_sram_1rw1r_64x256_8 style macro:
# address/enable sampled on the rising edge (setup about 0.17 ns in its
# liberty), data launched from the FALLING edge (clk-to-q about 0.4-0.5 ns).
# Margins below are deliberately conservative.
set period $::env(CLK_PERIOD_NS)
create_clock -name clk -period $period [get_ports clk]
set_clock_uncertainty 0.25 [get_clocks clk]
set_clock_transition 0.15 [get_clocks clk]

set non_clk_inputs [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
# token stream and reset from a registered host interface
set_input_delay [expr 0.2 * $period] -clock clk $non_clk_inputs
# weight data: falling-edge launch + 1.0 ns access/route margin
set_input_delay [expr 0.5 * $period + 1.0] -clock clk [get_ports {wm_rdata[*]}]
# weight address / enable: macro setup + 1.0 ns route margin
set_output_delay 1.2 -clock clk [get_ports {wm_addr[*] wm_ren}]
set_output_delay [expr 0.2 * $period] -clock clk [get_ports {in_ready out_valid out_class[*] acc_valid acc_idx[*] acc_val[*] phase[*]}]
set_load 0.02 [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 -pin X $non_clk_inputs
