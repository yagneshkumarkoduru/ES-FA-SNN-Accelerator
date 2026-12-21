`timescale 1ns / 1ps
// Top-level test of esfa_top_ice40 (ADAPT = 1): loads weights, per-neuron
// parameters and readout shifts through the narrow byte port, streams the
// token file of the first samples, and checks each out_class against the
// expected class of sim/trained_ref.py. Uses the iCE40 SPRAM simulation model
// (yosys share/ice40/cells_sim.v).
// Plusargs: +wmem +prm +ko +tok +ntok +exp (expected.txt) +nsamp
module tb_top_ice40;
    parameter P = 4;
    parameter N_IN = 140, N_HID = 128, N_OUT = 20;
    localparam HW = N_HID / P, OW = (N_OUT + P - 1) / P;
    localparam WM_DEPTH = N_IN * HW + N_HID * HW + N_HID * OW;
    localparam WB = P * 8;
    localparam CH_W = $clog2(N_IN);

    reg clk = 1'b0, rst_n = 1'b0;
    always #31.25 clk = ~clk;   // 16 MHz

    reg        mode = 1'b0, din_valid = 1'b0;
    reg  [9:0] din = 10'd0;
    wire       din_ready, out_valid;
    wire [4:0] out_class;

    esfa_top_ice40 #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .ADAPT(1), .P(P)) dut (
        .clk(clk), .rst_n(rst_n), .mode(mode), .din(din), .din_valid(din_valid),
        .din_ready(din_ready), .out_valid(out_valid), .out_class(out_class));

    reg [WB-1:0]   wmem [0:WM_DEPTH-1];
    reg [P*23-1:0] prm  [0:HW-1];
    reg [3:0]      ko   [0:OW*P-1];
    reg [CH_W+1:0] toks [0:3999999];
    integer expc [0:4095];
    integer ntok, nsamp, i, j, k, fd, r, idx, cls, got, ok, bad;
    reg [1023:0] fname;
    reg [3*WB-1:0] pw;
    reg [WB-1:0]   word;
    integer dummy;

    task send_byte(input [7:0] b);
        begin
            @(negedge clk); mode = 1'b1; din = {2'b00, b}; din_valid = 1'b1;
            @(negedge clk); din_valid = 1'b0;
        end
    endtask
    task send_word(input [WB-1:0] w);
        integer q;
        begin
            for (q = 0; q < P; q = q + 1) send_byte(w[q*8 +: 8]);
            @(negedge clk);   // let the SPRAM write / cfg write land
        end
    endtask

    always @(posedge clk) if (out_valid) begin
        if (out_class == expc[got]) ok = ok + 1; else begin bad = bad + 1; $display("MISMATCH sample %0d got %0d exp %0d", got, out_class, expc[got]); end
        got = got + 1;
    end

    initial begin
        got = 0; ok = 0; bad = 0;
        if (!$value$plusargs("wmem=%s", fname)) $finish; $readmemh(fname, wmem);
        if (!$value$plusargs("prm=%s", fname)) $finish; $readmemh(fname, prm);
        for (k = 0; k < OW*P; k = k + 1) ko[k] = 4'd0;
        if (!$value$plusargs("ko=%s", fname)) $finish; $readmemh(fname, ko, 0, N_OUT - 1);
        if (!$value$plusargs("ntok=%d", ntok)) $finish;
        if (!$value$plusargs("tok=%s", fname)) $finish; $readmemh(fname, toks, 0, ntok - 1);
        if (!$value$plusargs("nsamp=%d", nsamp)) nsamp = 3;
        if (!$value$plusargs("exp=%s", fname)) $finish;
        fd = $fopen(fname, "r");
        for (i = 0; i < nsamp; i = i + 1) begin
            r = $fscanf(fd, "%d %d", idx, cls); expc[i] = cls;
            for (j = 0; j < N_OUT; j = j + 1) r = $fscanf(fd, "%d", dummy);
        end
        $fclose(fd);
        repeat (4) @(posedge clk);
        @(negedge clk) rst_n = 1'b1;
        // weights, then 3 words per parameter word, then ko words
        for (i = 0; i < WM_DEPTH; i = i + 1) send_word(wmem[i]);
        for (i = 0; i < HW; i = i + 1) begin
            pw = {{(3*WB - P*23){1'b0}}, prm[i]};
            send_word(pw[0 +: WB]); send_word(pw[WB +: WB]); send_word(pw[2*WB +: WB]);
        end
        for (i = 0; i < OW; i = i + 1) begin
            word = {WB{1'b0}};
            for (k = 0; k < P; k = k + 1) word[k*3 +: 3] = ko[i*P + k][2:0];
            send_word(word);
        end
        // token stream
        @(negedge clk) mode = 1'b0;
        i = 0;
        while (i < ntok) begin
            @(negedge clk); din = toks[i]; din_valid = 1'b1;
            @(posedge clk); if (din_ready) i = i + 1;
        end
        @(negedge clk) din_valid = 1'b0;
        wait (got >= nsamp);
        repeat (40) @(posedge clk);
        $display("TOP RESULT samples=%0d ok=%0d bad=%0d", got, ok, bad);
        if (bad == 0 && got == nsamp) $display("PASS: top-level classes match the integer reference"); else $display("FAIL");
        $finish;
    end
endmodule
