`timescale 1ns / 1ps
// iCE40UP5K top: esfa_core + weight memory in the four SB_SPRAM256KA blocks
// (4 x 16-bit = 64-bit words = P*W_W with P = 8, W_W = 8).
//
// Narrow host port (fits the SG48 package):
//   mode = 0 : din[CH_W+1:0] is a token {op, chan} for the core
//   mode = 1 : weight load, din[7:0] is one byte; 8 bytes (little endian)
//              form one 64-bit word written at an auto-incrementing address
//              (reset to 0 by rst_n).
// Result: out_valid pulse with out_class.
module esfa_top_ice40 #(
    parameter N_IN  = 140,
    parameter N_HID = 128,
    parameter N_OUT = 20,
    parameter THETA = 64
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        mode,
    input  wire [9:0]  din,
    input  wire        din_valid,
    output wire        din_ready,
    output wire        out_valid,
    output wire [4:0]  out_class
);
    localparam P = 8, W_W = 8;
    localparam HW = N_HID / P, OW = (N_OUT + P - 1) / P;
    localparam WM_DEPTH = N_IN * HW + N_HID * HW + N_HID * OW;
    localparam AW = $clog2(WM_DEPTH);
    localparam CH_W = $clog2(N_IN);

    // ------------------------------------------------ weight loader
    reg  [55:0] ld_shift;
    reg  [2:0]  ld_cnt;
    reg  [13:0] ld_addr;
    reg         ld_we;
    reg  [63:0] ld_word;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_shift <= 56'd0; ld_cnt <= 3'd0; ld_addr <= 14'd0;
            ld_we <= 1'b0; ld_word <= 64'd0;
        end else begin
            ld_we <= 1'b0;
            if (ld_we) ld_addr <= ld_addr + 1'b1;
            if (mode && din_valid) begin
                if (ld_cnt == 3'd7) begin
                    ld_word <= {din[7:0], ld_shift};
                    ld_we   <= 1'b1;
                end
                ld_shift <= {din[7:0], ld_shift[55:8]};
                ld_cnt   <= ld_cnt + 1'b1;
            end
        end
    end

    // ------------------------------------------------ core
    wire          core_ready;
    wire          wm_ren;
    wire [AW-1:0] wm_addr;
    wire [63:0]   wm_rdata;
    wire          acc_valid;
    wire [4:0]    acc_idx;
    wire [23:0]   acc_val;
    wire [3:0]    phase;

    esfa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .P(P), .W_W(W_W),
                .THETA(THETA)) u_core (
        .clk(clk), .rst_n(rst_n),
        .in_valid(din_valid && !mode), .in_ready(core_ready),
        .in_op(din[CH_W+1:CH_W]), .in_chan(din[CH_W-1:0]),
        .wm_ren(wm_ren), .wm_addr(wm_addr), .wm_rdata(wm_rdata),
        .out_valid(out_valid), .out_class(out_class),
        .acc_valid(acc_valid), .acc_idx(acc_idx), .acc_val(acc_val),
        .phase(phase));
    assign din_ready = mode ? 1'b1 : core_ready;

    // ------------------------------------------------ SPRAM weight memory
    wire [13:0] sp_addr = ld_we ? ld_addr : {{(14 - AW){1'b0}}, wm_addr};
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : g_spram
            SB_SPRAM256KA u_sp (
                .ADDRESS(sp_addr),
                .DATAIN(ld_word[g*16 +: 16]),
                .MASKWREN(4'b1111),
                .WREN(ld_we),
                .CHIPSELECT(ld_we | wm_ren),
                .CLOCK(clk),
                .STANDBY(1'b0),
                .SLEEP(1'b0),
                .POWEROFF(1'b1),
                .DATAOUT(wm_rdata[g*16 +: 16])
            );
        end
    endgenerate
endmodule
