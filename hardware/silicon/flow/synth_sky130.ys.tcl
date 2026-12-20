# Yosys synthesis of esfa_core to the SKY130 HD standard-cell library
# (tt_025C_1v80). Word-level clock gating (ESFA_ICG) uses the library ICG
# cell sky130_fd_sc_hd__dlclkp_1.
# env: SIL_DIR, SC_LIB, OUT_DIR, CLK_PERIOD_PS, ICG (0/1)
yosys -import
set sil   $::env(SIL_DIR)
set lib   $::env(SC_LIB)
set out   $::env(OUT_DIR)
set per   $::env(CLK_PERIOD_PS)
set defs  {}
if {$::env(ICG) == 1} { set defs {-DESFA_ICG -DESFA_SKY130} }

set dont_use {-dont_use *probe* -dont_use *lpflow* -dont_use *clkdlybuf* -dont_use *dlygate*}

read_liberty -lib $lib
eval read_verilog $defs $sil/rtl/esfa_ram.v $sil/rtl/esfa_core.v
hierarchy -check -top esfa_core
synth -top esfa_core -flatten
opt -purge
eval dfflibmap -liberty $lib $dont_use
opt
eval abc -D $per -liberty $lib $dont_use
opt_clean -purge
setundef -zero
hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
splitnets
opt_clean -purge
insbuf -buf sky130_fd_sc_hd__buf_4 A X
check
tee -o $out/synth_stat.txt stat -liberty $lib
write_verilog -noattr -noexpr -nohex -nodec $out/esfa_core_synth.v
