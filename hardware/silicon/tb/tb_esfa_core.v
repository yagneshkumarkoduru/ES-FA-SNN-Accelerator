`timescale 1ns / 1ps
// Cycle-accurate testbench for esfa_core (RTL or gate-level netlist).
//
// Plusargs:
//   +wmem=<file>   weight memory image (hex, one word per line)
//   +tok=<file>    token stream (hex), samples back to back
//   +ntok=<n>      number of tokens in the file
//   +out=<file>    results file
//   +vcd=<file>    optional: dump DUT activity (whole run) for power analysis
//   +prm=<file>    ADAPT = 1 only: per-neuron parameter words (sim/trained_ref.py)
//   +ko=<file>     ADAPT = 1 only: readout leak shifts, one per class
//
// The weight memory is modelled here as a synchronous-read SRAM (latency 1),
// matching the SKY130 OpenRAM macro / iCE40 SPRAM behaviour.
//
// Per sample i the window is (out_valid of i-1, out_valid of i]; window 0
// starts at reset release. Every window contains exactly one CLEAR pass.
// Results line:  R <i> <class> <cycles> <wm_reads> <acc_0> ... <acc_{N_OUT-1}>
// Phase line:    P <i> <cycles in phase 0> ... <cycles in phase 10>
`ifndef CLK_PERIOD_NS
`define CLK_PERIOD_NS 20.0
`endif
module tb_esfa_core;
    // verilator tracing_off
    parameter N_IN      = 140;
    parameter N_HID     = 128;
    parameter N_OUT     = 20;
    parameter P         = 8;
    parameter W_W       = 8;
    parameter THETA     = 64;
    parameter RECURRENT = 1;
    parameter ACC_W     = 24;
    parameter MAXTOK    = 8000000;
    parameter ADAPT     = 0;
    parameter O_W       = (ADAPT != 0) ? 20 : 16;

    localparam HW       = N_HID / P;
    localparam OW       = (N_OUT + P - 1) / P;
    localparam WR_BASE  = N_IN * HW;
    localparam W2_BASE  = WR_BASE + (RECURRENT ? N_HID * HW : 0);
    localparam WM_DEPTH = W2_BASE + N_HID * OW;
    localparam AW       = $clog2(WM_DEPTH);
    localparam CH_W     = $clog2(N_IN);
    localparam OC_W     = $clog2(N_OUT);
    localparam NPH      = 11;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #(`CLK_PERIOD_NS / 2.0) clk = ~clk;

    // weight memory
    reg  [P*W_W-1:0] wmem [0:WM_DEPTH-1];
    reg  [P*W_W-1:0] wm_q;
    wire             wm_ren;
    wire [AW-1:0]    wm_addr;
    always @(posedge clk) if (wm_ren) wm_q <= wmem[wm_addr];

    // token source
    reg  [CH_W+1:0]  toks [0:MAXTOK-1];
    integer          ntok, tp;
    reg              cfg_done = 1'b0;
    wire             in_valid = rst_n && cfg_done && (tp < ntok);
    wire             in_ready;
    wire [1:0]       in_op    = toks[tp][CH_W+1:CH_W];
    wire [CH_W-1:0]  in_chan  = toks[tp][CH_W-1:0];

    wire             out_valid, acc_valid;
    wire [OC_W-1:0]  out_class, acc_idx;
    wire [ACC_W-1:0] acc_val;
    wire [3:0]       phase;

    // ADAPT = 1 configuration port
    reg                 cfg_prm_we = 1'b0, cfg_ko_we = 1'b0;
    reg  [$clog2(HW)-1:0] cfg_prm_addr = 0;
    reg  [P*23-1:0]     cfg_prm_data = 0;
    reg  [((OW > 1) ? $clog2(OW) : 1)-1:0] cfg_ko_addr = 0;
    reg  [P*3-1:0]      cfg_ko_data = 0;
    reg  [P*23-1:0]     prm_img [0:HW-1];
    reg  [3:0]          ko_img [0:OW*P-1];

    // verilator tracing_on
`ifdef GATE
    esfa_core dut (
`else
    esfa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .P(P), .W_W(W_W),
                .ACC_W(ACC_W), .THETA(THETA), .RECURRENT(RECURRENT),
                .ADAPT(ADAPT), .O_W(O_W)) dut (
`endif
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_ready(in_ready), .in_op(in_op), .in_chan(in_chan),
        .wm_ren(wm_ren), .wm_addr(wm_addr), .wm_rdata(wm_q),
        .out_valid(out_valid), .out_class(out_class),
        .acc_valid(acc_valid), .acc_idx(acc_idx), .acc_val(acc_val),
        .phase(phase),
        .cfg_prm_we(cfg_prm_we), .cfg_prm_addr(cfg_prm_addr), .cfg_prm_data(cfg_prm_data),
        .cfg_ko_we(cfg_ko_we), .cfg_ko_addr(cfg_ko_addr), .cfg_ko_data(cfg_ko_data));

    // verilator tracing_off
    // bookkeeping
    integer fo, k, sample, cyc, wmr;
    integer phc [0:NPH-1];
    reg signed [31:0] accs [0:N_OUT-1];
    reg [1023:0] fname;
    reg          dumping;

    always @(posedge clk) begin
        if (rst_n) begin
            cyc = cyc + 1;
            if (wm_ren) wmr = wmr + 1;
            if (phase < NPH) phc[phase] = phc[phase] + 1;
            if (in_valid && in_ready) tp <= tp + 1;
            if (acc_valid) accs[acc_idx] = {{(32 - ACC_W){acc_val[ACC_W-1]}}, acc_val};
            if (out_valid) begin
                $fwrite(fo, "R %0d %0d %0d %0d", sample, out_class, cyc, wmr);
                for (k = 0; k < N_OUT; k = k + 1) $fwrite(fo, " %0d", accs[k]);
                $fwrite(fo, "\n");
                $fwrite(fo, "P %0d", sample);
                for (k = 0; k < NPH; k = k + 1) $fwrite(fo, " %0d", phc[k]);
                $fwrite(fo, "\n");
                $fflush(fo);
                sample = sample + 1;
                cyc = 0; wmr = 0;
                for (k = 0; k < NPH; k = k + 1) phc[k] = 0;
            end
        end
    end

    initial begin
        tp = 0; sample = 0; cyc = 0; wmr = 0; dumping = 0;
        for (k = 0; k < NPH; k = k + 1) phc[k] = 0;
        if (!$value$plusargs("wmem=%s", fname)) begin $display("missing +wmem"); $finish; end
        $readmemh(fname, wmem);
        if (!$value$plusargs("tok=%s", fname)) begin $display("missing +tok"); $finish; end
        if (!$value$plusargs("ntok=%d", ntok)) begin $display("missing +ntok"); $finish; end
        $readmemh(fname, toks, 0, ntok - 1);
        if (!$value$plusargs("out=%s", fname)) fname = "tb_results.txt";
        fo = $fopen(fname, "w");
        if ($value$plusargs("vcd=%s", fname)) begin
            $dumpfile(fname);
            $dumpvars(0, dut);
            dumping = 1;
        end
        if (ADAPT != 0) begin
            if (!$value$plusargs("prm=%s", fname)) begin $display("missing +prm"); $finish; end
            $readmemh(fname, prm_img);
            if (!$value$plusargs("ko=%s", fname)) begin $display("missing +ko"); $finish; end
            for (k = 0; k < OW*P; k = k + 1) ko_img[k] = 4'd0;
            $readmemh(fname, ko_img, 0, N_OUT - 1);
        end
        repeat (3) @(posedge clk);
        @(negedge clk) rst_n = 1'b1;
        if (ADAPT != 0) begin
            for (k = 0; k < HW; k = k + 1) begin
                @(negedge clk) cfg_prm_we = 1'b1; cfg_prm_addr = k; cfg_prm_data = prm_img[k];
            end
            @(negedge clk) cfg_prm_we = 1'b0;
            for (k = 0; k < OW; k = k + 1) begin : ko_loop
                integer q2;
                @(negedge clk) cfg_ko_we = 1'b1; cfg_ko_addr = k;
                for (q2 = 0; q2 < P; q2 = q2 + 1) cfg_ko_data[q2*3 +: 3] = ko_img[k*P + q2][2:0];
            end
            @(negedge clk) cfg_ko_we = 1'b0;
        end
        @(negedge clk) cfg_done = 1'b1;
        // run until all tokens are consumed and the last result is out
        wait (tp >= ntok);
        @(posedge out_valid);
        // let the final CLEAR pass finish inside the dump window
        repeat (HW + 2) @(posedge clk);
        $fwrite(fo, "DONE tokens=%0d samples=%0d\n", tp, sample);
        $fclose(fo);
        if (dumping) $dumpflush;
        $finish;
    end
endmodule
