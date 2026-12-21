`timescale 1ns / 1ps
// iCE40UP5K top: esfa_core + weight memory in the four SB_SPRAM256KA blocks
// (4 x 16-bit = 64-bit words = P*W_W with P = 8, W_W = 8).
//
// Narrow host port (fits the SG48 package):
//   mode = 0 : din[CH_W+1:0] is a token {op, chan} for the core
//   mode = 1 : weight load, din[7:0] is one byte; 8 bytes (little endian)
//              form one 64-bit word written at an auto-incrementing address
//              (reset to 0 by rst_n).
//              With ADAPT = 1 the stream continues after the WM_DEPTH weight
//              words: 3 words per hidden word carry the per-lane parameter
//              word (low 184 bits = P x {b, a, kw, kv}), then OW words carry
//              the readout leak shifts (low 24 bits = P x 3 bits).
// Result: out_valid pulse with out_class.
module esfa_top_ice40 #(
    parameter N_IN  = 140,
    parameter N_HID = 128,
    parameter N_OUT = 20,
    parameter THETA = 64,
    parameter ADAPT = 0,
    parameter P     = 8        // lanes; P*8-bit weight words in P/2 SPRAM blocks (P = 4 or 8)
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
    localparam W_W = 8, WB = P * W_W, NSP = WB / 16;
    localparam HW = N_HID / P, OW = (N_OUT + P - 1) / P;
    localparam WM_DEPTH = N_IN * HW + N_HID * HW + N_HID * OW;
    localparam AW = $clog2(WM_DEPTH);
    localparam CH_W = $clog2(N_IN);
    localparam O_W  = ADAPT ? 20 : 16;

    // ------------------------------------------------ weight loader
    reg  [WB-9:0] ld_shift;
    reg  [2:0]  ld_cnt;
    reg  [13:0] ld_addr;
    reg         ld_we;
    reg  [WB-1:0] ld_word;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_shift <= {(WB-8){1'b0}}; ld_cnt <= 3'd0; ld_addr <= 14'd0;
            ld_we <= 1'b0; ld_word <= {WB{1'b0}};
        end else begin
            ld_we <= 1'b0;
            if (ld_we) ld_addr <= ld_addr + 1'b1;
            if (mode && din_valid) begin
                if (ld_cnt == P - 1) begin
                    ld_word <= {din[7:0], ld_shift};
                    ld_we   <= 1'b1;
                    ld_cnt  <= 3'd0;
                end else begin
                    ld_cnt  <= ld_cnt + 1'b1;
                end
                ld_shift <= {din[7:0], ld_shift[WB-9:8]};
            end
        end
    end

    // ------------------------------------------------ ADAPT = 1 parameter loader
    // counters instead of address arithmetic (no divider on the load path)
    localparam HAW = (HW > 1) ? $clog2(HW) : 1, OAW = (OW > 1) ? $clog2(OW) : 1;
    reg          in_wt;                 // still loading weight words
    wire         ld_wt = ld_we && in_wt;
    reg  [1:0]   ph;                    // word within a 3-word parameter group
    reg  [HAW:0] pidx;                  // parameter words written so far
    reg  [OAW:0] kidx;                  // ko words written so far
    reg  [2*WB-1:0] pw_acc;
    reg          cfg_prm_we, cfg_ko_we;
    reg  [HAW-1:0] cfg_prm_addr;
    reg  [OAW-1:0] cfg_ko_addr;
    reg  [P*23-1:0] cfg_prm_data;
    reg  [P*3-1:0]  cfg_ko_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_wt <= 1'b1; ph <= 2'd0; pidx <= {(HAW+1){1'b0}}; kidx <= {(OAW+1){1'b0}};
            pw_acc <= {2*WB{1'b0}}; cfg_prm_we <= 1'b0; cfg_ko_we <= 1'b0;
            cfg_prm_addr <= {HAW{1'b0}}; cfg_ko_addr <= {OAW{1'b0}};
            cfg_prm_data <= {P*23{1'b0}}; cfg_ko_data <= {P*3{1'b0}};
        end else begin
            cfg_prm_we <= 1'b0; cfg_ko_we <= 1'b0;
            if (ld_we && in_wt && ld_addr == WM_DEPTH - 1) in_wt <= 1'b0;
            if (ADAPT != 0 && ld_we && !in_wt) begin
                if (pidx < HW) begin
                    if (ph == 2'd2) begin
                        cfg_prm_data <= {ld_word, pw_acc} >> 0;
                        cfg_prm_addr <= pidx[HAW-1:0];
                        cfg_prm_we   <= 1'b1;
                        pidx <= pidx + 1'b1;
                        ph   <= 2'd0;
                    end else begin
                        pw_acc <= {ld_word, pw_acc[2*WB-1:WB]};
                        ph     <= ph + 1'b1;
                    end
                end else if (kidx < OW) begin
                    cfg_ko_data <= ld_word[P*3-1:0];
                    cfg_ko_addr <= kidx[OAW-1:0];
                    cfg_ko_we   <= 1'b1;
                    kidx <= kidx + 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------ core
    wire          core_ready;
    wire          wm_ren;
    wire [AW-1:0] wm_addr;
    wire [WB-1:0] wm_rdata;
    wire          acc_valid;
    wire [4:0]    acc_idx;
    wire [23:0]   acc_val;
    wire [3:0]    phase;

    esfa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .P(P), .W_W(W_W),
                .THETA(THETA), .ADAPT(ADAPT), .O_W(O_W)) u_core (
        .clk(clk), .rst_n(rst_n),
        .in_valid(din_valid && !mode), .in_ready(core_ready),
        .in_op(din[CH_W+1:CH_W]), .in_chan(din[CH_W-1:0]),
        .wm_ren(wm_ren), .wm_addr(wm_addr), .wm_rdata(wm_rdata),
        .out_valid(out_valid), .out_class(out_class),
        .acc_valid(acc_valid), .acc_idx(acc_idx), .acc_val(acc_val),
        .phase(phase),
        .cfg_prm_we(cfg_prm_we), .cfg_prm_addr(cfg_prm_addr), .cfg_prm_data(cfg_prm_data),
        .cfg_ko_we(cfg_ko_we), .cfg_ko_addr(cfg_ko_addr), .cfg_ko_data(cfg_ko_data));
    assign din_ready = mode ? 1'b1 : core_ready;

    // ------------------------------------------------ SPRAM weight memory
    wire [13:0] sp_addr = ld_wt ? ld_addr : {{(14 - AW){1'b0}}, wm_addr};
    genvar g;
    generate
        for (g = 0; g < NSP; g = g + 1) begin : g_spram
            SB_SPRAM256KA u_sp (
                .ADDRESS(sp_addr),
                .DATAIN(ld_word[g*16 +: 16]),
                .MASKWREN(4'b1111),
                .WREN(ld_wt),
                .CHIPSELECT(ld_wt | wm_ren),
                .CLOCK(clk),
                .STANDBY(1'b0),
                .SLEEP(1'b0),
                .POWEROFF(1'b1),
                .DATAOUT(wm_rdata[g*16 +: 16])
            );
        end
    endgenerate
endmodule
