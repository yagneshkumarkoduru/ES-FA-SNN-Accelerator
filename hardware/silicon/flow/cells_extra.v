// Functional model of the SKY130 HD integrated clock gate, used with the
// liberty-derived cell models (Yosys read_liberty does not model the
// clock_gating_integrated_cell statetable). Latch is transparent while CLK
// is low; GCLK = CLK & latched GATE.
module sky130_fd_sc_hd__dlclkp_1 (CLK, GATE, GCLK);
    input  CLK;
    input  GATE;
    output GCLK;
    reg gl;
    always @(*) if (!CLK) gl = GATE;
    assign GCLK = CLK & gl;
endmodule
