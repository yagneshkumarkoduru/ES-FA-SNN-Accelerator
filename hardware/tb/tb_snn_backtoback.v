`timescale 1ns / 1ps

// Directed test for the same-neuron read-after-write interlock in snn_top.
//
// Two back-to-back events for one neuron must both land on the membrane.
// With synaptic weight 40 and threshold 64: the first update reaches 40
// (no spike), the second integrates on top of it (40 - 5 + 40 = 75) and
// spikes. Without the interlock the second update reads a stale membrane of
// 0, stays at 40, and no spike is ever produced, so this bench fails on the
// pre-interlock RTL.
module tb_snn_backtoback;
    reg clk = 0;
    always #5 clk = ~clk;

    reg rst_n;
    reg in_valid;
    reg in_spike;
    reg [6:0] in_neuron_id;
    reg [15:0] in_timestamp;

    reg cfg_weight_we;
    reg [0:0] cfg_weight_bank;
    reg [5:0] cfg_weight_addr;
    reg [7:0] cfg_weight_data;

    wire out_valid;
    wire out_spike;
    wire [6:0] out_neuron_id;
    wire [15:0] out_timestamp;
    wire [31:0] adv_drop_count;
    wire [31:0] basic_ops_unused;
    wire [31:0] advanced_ops;
    wire [31:0] pe_ops;

    integer spike_count;
    integer errors;

    snn_top #(
        .NUM_NEURONS(128),
        .NEURON_ID_W(7),
        .TS_WIDTH(16),
        .STATE_WIDTH(16),
        .WEIGHT_ADDR_W(6)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .mode_advanced(1'b1),
        .in_valid(in_valid),
        .in_spike(in_spike),
        .in_neuron_id(in_neuron_id),
        .in_timestamp(in_timestamp),
        .cfg_weight_we(cfg_weight_we),
        .cfg_weight_bank(cfg_weight_bank),
        .cfg_weight_addr(cfg_weight_addr),
        .cfg_weight_data(cfg_weight_data),
        .out_valid(out_valid),
        .out_spike(out_spike),
        .out_neuron_id(out_neuron_id),
        .out_timestamp(out_timestamp),
        .adv_event_drop_count(adv_drop_count),
        .basic_op_count(basic_ops_unused),
        .advanced_op_count(advanced_ops),
        .pe_op_count(pe_ops)
    );

    always @(posedge clk) begin
        if (out_valid && out_spike) begin
            spike_count <= spike_count + 1;
        end
    end

    initial begin
        rst_n = 0;
        in_valid = 0;
        in_spike = 0;
        in_neuron_id = 0;
        in_timestamp = 0;
        cfg_weight_we = 0;
        cfg_weight_bank = 0;
        cfg_weight_addr = 0;
        cfg_weight_data = 0;
        spike_count = 0;
        errors = 0;

        repeat (3) @(posedge clk);
        rst_n <= 1;

        // Neuron 0 synaptic weight = 40 (bank 0, address 0).
        @(posedge clk);
        cfg_weight_we   <= 1'b1;
        cfg_weight_bank <= 1'b0;
        cfg_weight_addr <= 6'd0;
        cfg_weight_data <= 8'd40;
        @(posedge clk);
        cfg_weight_we   <= 1'b0;

        repeat (4) @(posedge clk);

        // Two back-to-back spike events for neuron 0, one cycle apart.
        @(posedge clk);
        in_valid     <= 1'b1;
        in_spike     <= 1'b1;
        in_neuron_id <= 7'd0;
        in_timestamp <= 16'd1;
        @(posedge clk);
        in_timestamp <= 16'd2;
        @(posedge clk);
        in_valid     <= 1'b0;
        in_spike     <= 1'b0;

        // Drain the queue and the interlocked second update.
        repeat (60) @(posedge clk);

        if (advanced_ops !== 32'd2) begin
            $display("FAIL: advanced scheduler ran %0d ops, expected 2.", advanced_ops);
            errors = errors + 1;
        end
        if (pe_ops !== 32'd2) begin
            $display("FAIL: PE completed %0d ops, expected 2.", pe_ops);
            errors = errors + 1;
        end
        if (adv_drop_count !== 32'd0) begin
            $display("FAIL: %0d routed events were dropped.", adv_drop_count);
            errors = errors + 1;
        end
        if (spike_count !== 1) begin
            $display("FAIL: expected exactly 1 accumulated spike, got %0d.", spike_count);
            errors = errors + 1;
        end

        if (errors == 0) begin
            $display("PASS: back-to-back same-neuron events both applied (2 ops, 1 accumulated spike).");
        end else begin
            $display("FAIL: %0d checks failed.", errors);
        end
        #20;
        $finish;
    end
endmodule
