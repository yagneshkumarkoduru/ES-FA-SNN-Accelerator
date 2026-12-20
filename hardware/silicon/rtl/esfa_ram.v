`timescale 1ns / 1ps
// Simple dual-port state memory: one synchronous write, one synchronous
// read (read register only updates when re = 1).
// Read-during-write to the same address returns the OLD word (read-first);
// esfa_core forwards around that case, so the behaviour is identical in RTL,
// gate-level and FPGA (EBR) implementations.
//
// `define ESFA_ICG: word-level clock gating (one integrated clock gate per
// word plus one for the read register). This is the ASIC build: a word's
// flip-flops only see a clock edge when that word is written. With
// ESFA_SKY130 the gate is the SKY130 sky130_fd_sc_hd__dlclkp_1 cell.
module esfa_ram #(
    parameter W  = 64,
    parameter D  = 32,
    parameter AW = 5
) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [W-1:0]  wdata,
    input  wire          re,
    input  wire [AW-1:0] raddr,
    output reg  [W-1:0]  rdata
);
`ifdef ESFA_ICG
    wire [W-1:0] words [0:D-1];
    genvar k;
    generate
        for (k = 0; k < D; k = k + 1) begin : g_word
            wire       gclk;
            reg [W-1:0] q;
            esfa_icg u_icg (.clk(clk), .en(we && (waddr == k)), .gclk(gclk));
            always @(posedge gclk) q <= wdata;
            assign words[k] = q;
        end
    endgenerate
    wire rclk;
    esfa_icg u_ricg (.clk(clk), .en(re), .gclk(rclk));
    always @(posedge rclk) rdata <= words[raddr];
`else
    reg [W-1:0] mem [0:D-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (re) rdata <= mem[raddr];
    end
`endif
endmodule

`ifdef ESFA_ICG
// Integrated clock gate (latch-based, glitch-free).
module esfa_icg (
    input  wire clk,
    input  wire en,
    output wire gclk
);
`ifdef ESFA_SKY130
    sky130_fd_sc_hd__dlclkp_1 u_cg (.CLK(clk), .GATE(en), .GCLK(gclk));
`else
    reg en_l;
    always @(*) if (!clk) en_l = en;
    assign gclk = clk & en_l;
`endif
endmodule
`endif
