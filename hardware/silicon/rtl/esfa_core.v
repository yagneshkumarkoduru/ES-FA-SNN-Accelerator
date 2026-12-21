`timescale 1ns / 1ps
// =============================================================================
// esfa_core: event-driven, time-multiplexed SNN inference datapath
//
// Network: N_IN inputs -> N_HID recurrent LIF neurons -> N_OUT leaky
// integrator readout neurons, signed W_W-bit integer weights, V_W-bit
// saturating membranes, shift-only leak  v <- v - (v >>> LEAK_SHIFT)
// (LEAK_SHIFT = 3 gives the 1 - 2^-3 decay), subtractive reset.
//
// The core processes P neurons ("lanes") per clock. One weight word holds P
// weights; the weight memory is EXTERNAL to this module (synchronous read,
// latency 1) so that the ASIC flow can account for it as an SRAM macro and
// the FPGA top can map it to SPRAM.
//
// Bit-exact semantics (mirrored by sim/esfa_ref.py), per time step t:
//   1. recurrent: for each hidden spike j of step t-1 (ascending j)
//                 v[i] = sat(v[i] + Wr[j][i])             for all i
//   2. input:     for each input event c of step t (stream order)
//                 v[i] = sat(v[i] + W1[c][i])             for all i
//   3. fire:      s[i] = v[i] >= THETA ; if s[i]: v[i] -= THETA
//                 v[i] = v[i] - (v[i] >>> LEAK_SHIFT)
//   4. readout:   for each spike j of step t (ascending j)
//                 o[k] = sat(o[k] + W2[j][k])             for all k
//                 acc[k] += o[k] ; o[k] = o[k] - (o[k] >>> LEAK_SHIFT)
// At end of sample: class = first argmax(acc); all state cleared.
//
// ADAPT = 1 build (trained ShiftAdapt models of experiments/shd_clean,
// bit-exact with experiments/shd_clean/intsim.py and sim/trained_ref.py):
//   * hidden synaptic adds wrap at V_W bits (no saturation);
//   * the v memory holds the base value vb = v - (v >>> kv) - w of the
//     previous step, so after the synaptic adds of step t it holds
//     v' = wrap(v - (v >>> kv) + i - w) exactly as intsim (sums mod 2^V_W);
//   * fire: z = v' >= THETA ; v = z ? 0 : v'  (reset to zero);
//           w = wrap(w - (w >>> kw) + ((a*v) >>> 8) + (z ? b : 0));
//           vb = wrap(v - (v >>> kv) - w)
//     with per-neuron kv (3 bit), kw (4 bit), a, b (8 bit signed) from the
//     parameter memory and a second state memory for w;
//   * readout: O_W-bit accumulation without saturation and a per-class leak
//     shift ko (3 bit): o += W2 rows; acc += o; o = o - (o >>> ko).
// Parameters and ko are written through the cfg_* ports before inference.
//
// Token stream (in_op): 00 input event on channel in_chan, 01 end of time
// step, 10 end of sample. Weight memory layout (word addresses):
//   W1 row c : c*HW            (HW = N_HID/P words per row)
//   Wr row j : WR_BASE + j*HW
//   W2 row j : W2_BASE + j*OW  (OW = ceil(N_OUT/P))
// Lane b of word w of a row addresses neuron w*P + b; weight bits
// [b*W_W +: W_W].
// =============================================================================
module esfa_core #(
    parameter N_IN       = 140,
    parameter N_HID      = 128,
    parameter N_OUT      = 20,
    parameter P          = 8,
    parameter W_W        = 8,
    parameter V_W        = 16,
    parameter ACC_W      = 24,
    parameter LEAK_SHIFT = 3,
    parameter THETA      = 64,
    parameter RECURRENT  = 1,
    parameter ADAPT      = 0,
    parameter O_W        = V_W,
    // derived, do not override
    parameter HW         = N_HID / P,
    parameter OW         = (N_OUT + P - 1) / P,
    parameter WR_BASE    = N_IN * HW,
    parameter W2_BASE    = WR_BASE + (RECURRENT ? N_HID * HW : 0),
    parameter WM_DEPTH   = W2_BASE + N_HID * OW,
    parameter AW         = $clog2(WM_DEPTH),
    parameter CH_W       = (N_IN  > 1) ? $clog2(N_IN)  : 1,
    parameter OC_W       = (N_OUT > 1) ? $clog2(N_OUT) : 1,
    parameter HAW_P      = (HW > 1) ? $clog2(HW) : 1,
    parameter OAW_P      = (OW > 1) ? $clog2(OW) : 1
) (
    input  wire                 clk,
    input  wire                 rst_n,

    // token stream
    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire [1:0]           in_op,
    input  wire [CH_W-1:0]      in_chan,

    // external weight memory (synchronous read, 1-cycle latency)
    output wire                 wm_ren,
    output wire [AW-1:0]        wm_addr,
    input  wire [P*W_W-1:0]     wm_rdata,

    // result
    output reg                  out_valid,
    output reg  [OC_W-1:0]      out_class,
    output reg                  acc_valid,
    output reg  [OC_W-1:0]      acc_idx,
    output reg  [ACC_W-1:0]     acc_val,

    // telemetry
    output wire [3:0]           phase,

    // ADAPT = 1 configuration (ignored when ADAPT = 0): per-lane parameter
    // word {b[8], a[8], kw[4], kv[3]} x P for hidden word cfg_prm_addr, and
    // P readout leak shifts ko[3] for readout word cfg_ko_addr
    input  wire                 cfg_prm_we,
    input  wire [HAW_P-1:0]     cfg_prm_addr,
    input  wire [P*23-1:0]      cfg_prm_data,
    input  wire                 cfg_ko_we,
    input  wire [OAW_P-1:0]     cfg_ko_addr,
    input  wire [P*3-1:0]       cfg_ko_data
);
    // ------------------------------------------------------------------
    localparam OW_PAD = OW * P;
    localparam NWMAX  = (HW > OW) ? HW : OW;
    localparam WI_W   = (NWMAX > 1) ? $clog2(NWMAX) : 1;
    localparam HA_W   = (HW > 1) ? $clog2(HW) : 1;
    localparam OA_W   = (OW > 1) ? $clog2(OW) : 1;
    localparam LN_W   = $clog2(HW + 1);
    localparam PB_W   = (P > 1) ? $clog2(P) : 1;
    localparam J_W    = (N_HID > 1) ? $clog2(N_HID) : 1;

    localparam [1:0] OP_EVENT = 2'b00, OP_EOSTEP = 2'b01, OP_EOSAMPLE = 2'b10;

    localparam [3:0] S_IDLE   = 4'd0,
                     S_INROW  = 4'd1,
                     S_REC    = 4'd2,
                     S_FIRE   = 4'd3,
                     S_FDRAIN = 4'd4,
                     S_OSYN   = 4'd5,
                     S_OLEAK  = 4'd6,
                     S_ARGMAX = 4'd7,
                     S_RESULT = 4'd8,
                     S_CLEAR  = 4'd9,
                     S_ARGWAIT= 4'd10;

    // stage-2 operation codes
    localparam [2:0] Q_NONE = 3'd0, Q_ADDH = 3'd1, Q_ADDO = 3'd2,
                     Q_FIRE = 3'd3, Q_LEAKO = 3'd4;

    localparam signed [V_W-1:0] TH = THETA;

    reg [3:0]        state;
    reg              rec_pending;
    reg [WI_W-1:0]   r_widx;
    reg [AW-1:0]     r_base;

    // spike list (one entry per hidden word with at least one spike)
    reg [HA_W-1:0]   lst_word [0:HW-1];
    reg [P-1:0]      lst_mask [0:HW-1];
    reg [LN_W-1:0]   lst_n;
    reg [LN_W-1:0]   l_idx;
    reg [HA_W-1:0]   l_word;
    reg [P-1:0]      l_mask;

    // readout accumulators live in u_amem (OW words of P accumulators)
    reg [OC_W-1:0]   a_idx;
    reg              am_v;
    reg [OC_W-1:0]   am_i;
    reg [ACC_W-1:0]  best_val;
    reg [OC_W-1:0]   best_idx;

    assign phase = state;

    // ------------------------------------------------------------------
    // helpers
    function [PB_W-1:0] lsb_idx;
        input [P-1:0] m;
        integer i;
        begin
            lsb_idx = {PB_W{1'b0}};
            for (i = P - 1; i >= 0; i = i - 1)
                if (m[i]) lsb_idx = i;
        end
    endfunction

    wire [PB_W-1:0] l_bit   = lsb_idx(l_mask);
    wire [J_W-1:0]  l_j     = l_word * P + l_bit;
    wire [P-1:0]    l_mask_next = l_mask & ~({{(P-1){1'b0}}, 1'b1} << l_bit);

    wire [WI_W-1:0] nw_last = (state == S_OSYN || state == S_OLEAK) ? (OW - 1) : (HW - 1);
    wire            row_last = (r_widx == nw_last);

    // ------------------------------------------------------------------
    // token acceptance
    wire idle_take  = (state == S_IDLE) && in_valid &&
                      !(rec_pending && in_op != OP_EOSAMPLE);
    wire inrow_take = (state == S_INROW) && row_last && in_valid && (in_op == OP_EVENT);
    assign in_ready = ((state == S_IDLE) && !(rec_pending && in_op != OP_EOSAMPLE)) ||
                      ((state == S_INROW) && row_last && (in_op == OP_EVENT));

    // ------------------------------------------------------------------
    // issue stage (combinational decode of the current state)
    reg  [2:0]      iss_op;
    reg  [AW-1:0]   iss_addr;
    always @(*) begin
        iss_op   = Q_NONE;
        iss_addr = {AW{1'b0}};
        case (state)
            S_INROW: begin iss_op = Q_ADDH;  iss_addr = r_base + r_widx; end
            S_REC:   begin iss_op = Q_ADDH;  iss_addr = WR_BASE + l_j * HW + r_widx; end
            S_OSYN:  begin iss_op = Q_ADDO;  iss_addr = W2_BASE + l_j * OW + r_widx; end
            S_FIRE:  begin iss_op = Q_FIRE;  end
            S_OLEAK: begin iss_op = Q_LEAKO; end
            default: ;
        endcase
    end

    assign wm_ren  = (iss_op == Q_ADDH) || (iss_op == Q_ADDO);
    assign wm_addr = iss_addr;

    // ------------------------------------------------------------------
    // state memories
    wire              v_re = (iss_op == Q_ADDH) || (iss_op == Q_FIRE);
    wire              o_re = (iss_op == Q_ADDO) || (iss_op == Q_LEAKO);
    wire [HA_W-1:0]   v_raddr = r_widx[HA_W-1:0];
    wire [OA_W-1:0]   o_raddr = r_widx[OA_W-1:0];
    wire [P*V_W-1:0]  v_rdata;
    wire [P*O_W-1:0]  o_rdata;
    reg               v_we, o_we;
    reg  [HA_W-1:0]   v_waddr;
    reg  [OA_W-1:0]   o_waddr;
    reg  [P*V_W-1:0]  v_wdata;
    reg  [P*O_W-1:0]  o_wdata;

    esfa_ram #(.W(P*V_W), .D(HW), .AW(HA_W)) u_vmem (
        .clk(clk), .we(v_we), .waddr(v_waddr), .wdata(v_wdata),
        .re(v_re), .raddr(v_raddr), .rdata(v_rdata));
    esfa_ram #(.W(P*O_W), .D(OW), .AW(OA_W)) u_omem (
        .clk(clk), .we(o_we), .waddr(o_waddr), .wdata(o_wdata),
        .re(o_re), .raddr(o_raddr), .rdata(o_rdata));

    // ADAPT = 1: adaptation state, per-neuron parameters, readout shifts
    wire              f_re = (iss_op == Q_FIRE);
    wire [P*V_W-1:0]  u_rdata;
    wire [P*23-1:0]   prm_rdata;
    reg               u_we;
    reg  [HA_W-1:0]   u_waddr;
    reg  [P*V_W-1:0]  u_wdata;
    reg  [3*OW*P-1:0] ko_r;
    generate
        if (ADAPT != 0) begin : g_adapt_mem
            esfa_ram #(.W(P*V_W), .D(HW), .AW(HA_W)) u_umem (
                .clk(clk), .we(u_we), .waddr(u_waddr), .wdata(u_wdata),
                .re(f_re), .raddr(v_raddr), .rdata(u_rdata));
            esfa_ram #(.W(P*23), .D(HW), .AW(HA_W)) u_pmem (
                .clk(clk), .we(cfg_prm_we), .waddr(cfg_prm_addr[HA_W-1:0]), .wdata(cfg_prm_data),
                .re(f_re), .raddr(v_raddr), .rdata(prm_rdata));
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) ko_r <= {3*OW*P{1'b0}};
                else if (cfg_ko_we) ko_r[cfg_ko_addr*3*P +: 3*P] <= cfg_ko_data;
            end
        end else begin : g_no_adapt_mem
            assign u_rdata   = {P*V_W{1'b0}};
            assign prm_rdata = {P*23{1'b0}};
            always @(*) ko_r = {3*OW*P{1'b0}};
        end
    endgenerate

    // accumulator memory: read with omem in OLEAK, word a_idx/P in ARGMAX
    wire              a_re    = (iss_op == Q_LEAKO) || (state == S_ARGMAX);
    wire [OA_W-1:0]   a_raddr = (state == S_ARGMAX) ? (a_idx / P) : r_widx[OA_W-1:0];
    wire [P*ACC_W-1:0] a_rdata;
    reg               a_we;
    reg  [OA_W-1:0]   a_waddr;
    reg  [P*ACC_W-1:0] a_wdata;
    esfa_ram #(.W(P*ACC_W), .D(OW), .AW(OA_W)) u_amem (
        .clk(clk), .we(a_we), .waddr(a_waddr), .wdata(a_wdata),
        .re(a_re), .raddr(a_raddr), .rdata(a_rdata));

    // read-during-write forwarding (memory is read-first)
    reg              v_fwd, o_fwd;
    reg [P*V_W-1:0]  v_fwd_d;
    reg [P*O_W-1:0]  o_fwd_d;
    always @(posedge clk) begin
        v_fwd   <= v_we && (v_waddr == v_raddr);
        o_fwd   <= o_we && (o_waddr == o_raddr);
        v_fwd_d <= v_wdata;
        o_fwd_d <= o_wdata;
    end
    wire [P*V_W-1:0] v_cur = v_fwd ? v_fwd_d : v_rdata;
    wire [P*O_W-1:0] o_cur = o_fwd ? o_fwd_d : o_rdata;
    // the u memory is only read in FIRE and written in FIRE; consecutive FIRE
    // words have different addresses, so it needs no forwarding

    // ------------------------------------------------------------------
    // stage 2: lane arithmetic
    reg  [2:0]      p_op;
    reg  [WI_W-1:0] p_addr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p_op   <= Q_NONE;
            p_addr <= {WI_W{1'b0}};
        end else begin
            p_op   <= iss_op;
            p_addr <= r_widx;
        end
    end

    wire [P*V_W-1:0] lane_vadd, lane_vfire, lane_unew;
    wire [P*O_W-1:0] lane_oadd, lane_oleak;
    wire [P*ACC_W-1:0] lane_acc;
    wire [P-1:0]     lane_spk;

    genvar b;
    generate
        for (b = 0; b < P; b = b + 1) begin : g_lane
            wire signed [V_W-1:0] sv  = v_cur[b*V_W +: V_W];
            wire signed [O_W-1:0] so  = o_cur[b*O_W +: O_W];
            wire signed [W_W-1:0] w   = wm_rdata[b*W_W +: W_W];
            wire signed [V_W:0]   sum = {sv[V_W-1], sv} + {{(V_W + 1 - W_W){w[W_W-1]}}, w};
            wire                  spk = (p_op == Q_FIRE) && (sv >= TH);
            wire [ACC_W-1:0]      an  = a_rdata[b*ACC_W +: ACC_W] +
                                        {{(ACC_W - O_W){so[O_W-1]}}, so};
            assign lane_spk[b] = spk;
            assign lane_acc[b*ACC_W +: ACC_W] = an;
            if (ADAPT == 0) begin : g_lif
                wire                  ovf = sum[V_W] ^ sum[V_W-1];
                wire signed [V_W-1:0] sat = ovf ? {sum[V_W], {(V_W-1){~sum[V_W]}}} : sum[V_W-1:0];
                wire signed [V_W-1:0] vp  = spk ? (sv - TH) : sv;
                wire signed [V_W-1:0] vl  = vp - (vp >>> LEAK_SHIFT);
                wire signed [O_W:0]   osm = {so[O_W-1], so} + {{(O_W + 1 - W_W){w[W_W-1]}}, w};
                wire                  oov = osm[O_W] ^ osm[O_W-1];
                wire signed [O_W-1:0] osa = oov ? {osm[O_W], {(O_W-1){~osm[O_W]}}} : osm[O_W-1:0];
                assign lane_vadd [b*V_W +: V_W] = sat;
                assign lane_vfire[b*V_W +: V_W] = vl;
                assign lane_unew [b*V_W +: V_W] = {V_W{1'b0}};
                assign lane_oadd [b*O_W +: O_W] = osa;
                assign lane_oleak[b*O_W +: O_W] = so - (so >>> LEAK_SHIFT);
            end else begin : g_shiftadapt
                wire [22:0]           pr  = prm_rdata[b*23 +: 23];
                wire [2:0]            kv  = pr[2:0];
                wire [3:0]            kw  = pr[6:3];
                wire signed [7:0]     pa  = pr[14:7];
                wire signed [7:0]     pb  = pr[22:15];
                wire signed [V_W-1:0] su  = u_rdata[b*V_W +: V_W];
                wire [2:0]            ko  = ko_r[(p_addr[OA_W-1:0] * P + b) * 3 +: 3];
                wire signed [V_W-1:0] vr  = spk ? {V_W{1'b0}} : sv;
                wire signed [V_W+7:0] prod = pa * vr;
                wire signed [V_W+7:0] prs  = prod >>> 8;
                // keep every operand signed and V_W wide so that >>> is arithmetic
                wire signed [V_W-1:0] ush = su >>> kw;
                wire signed [V_W-1:0] pls = prs[V_W-1:0];
                wire signed [V_W-1:0] bz  = spk ? {{(V_W - 8){pb[7]}}, pb} : {V_W{1'b0}};
                wire signed [V_W-1:0] un  = su - ush + pls + bz;
                wire signed [V_W-1:0] vsh = vr >>> kv;
                wire signed [V_W-1:0] vb  = vr - vsh - un;
                wire signed [O_W-1:0] osh = so >>> ko;
                wire signed [O_W-1:0] wex = {{(O_W - W_W){w[W_W-1]}}, w};
                assign lane_vadd [b*V_W +: V_W] = sum[V_W-1:0];
                assign lane_vfire[b*V_W +: V_W] = vb;
                assign lane_unew [b*V_W +: V_W] = un;
                assign lane_oadd [b*O_W +: O_W] = so + wex;
                assign lane_oleak[b*O_W +: O_W] = so - osh;
            end
        end
    endgenerate

    // stage-2 write-back straight into the state memories (and the CLEAR
    // pass, which never overlaps a stage-2 operation)
    always @(*) begin
        v_we = 1'b0; v_waddr = p_addr[HA_W-1:0]; v_wdata = lane_vadd;
        u_we = 1'b0; u_waddr = p_addr[HA_W-1:0]; u_wdata = lane_unew;
        o_we = 1'b0; o_waddr = p_addr[OA_W-1:0]; o_wdata = lane_oadd;
        a_we = 1'b0; a_waddr = p_addr[OA_W-1:0]; a_wdata = lane_acc;
        case (p_op)
            Q_ADDH:  begin v_we = 1'b1; end
            Q_FIRE:  begin v_we = 1'b1; v_wdata = lane_vfire; u_we = (ADAPT != 0); end
            Q_ADDO:  begin o_we = 1'b1; end
            Q_LEAKO: begin o_we = 1'b1; o_wdata = lane_oleak; a_we = 1'b1; end
            default: ;
        endcase
        if (state == S_CLEAR) begin
            v_we = (r_widx < HW); v_waddr = r_widx[HA_W-1:0]; v_wdata = {P*V_W{1'b0}};
            u_we = (ADAPT != 0) && (r_widx < HW); u_waddr = r_widx[HA_W-1:0]; u_wdata = {P*V_W{1'b0}};
            o_we = (r_widx < OW); o_waddr = r_widx[OA_W-1:0]; o_wdata = {P*O_W{1'b0}};
            a_we = (r_widx < OW); a_waddr = r_widx[OA_W-1:0]; a_wdata = {P*ACC_W{1'b0}};
        end
    end

    // argmax lane select (registered read data of word am_i / P)
    reg [ACC_W-1:0] am_val;
    integer q;
    always @(*) begin
        am_val = {ACC_W{1'b0}};
        for (q = 0; q < P; q = q + 1)
            if ((am_i % P) == q) am_val = a_rdata[q*ACC_W +: ACC_W];
    end

    // ------------------------------------------------------------------
    // control + write-back
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_CLEAR;
            rec_pending <= 1'b0;
            r_widx      <= {WI_W{1'b0}};
            r_base      <= {AW{1'b0}};
            lst_n       <= {LN_W{1'b0}};
            l_idx       <= {LN_W{1'b0}};
            l_word      <= {HA_W{1'b0}};
            l_mask      <= {P{1'b0}};
            a_idx       <= {OC_W{1'b0}};
            best_val    <= {ACC_W{1'b0}};
            best_idx    <= {OC_W{1'b0}};
            out_valid   <= 1'b0;
            out_class   <= {OC_W{1'b0}};
            acc_valid   <= 1'b0;
            acc_idx     <= {OC_W{1'b0}};
            acc_val     <= {ACC_W{1'b0}};
            am_v        <= 1'b0;
            am_i        <= {OC_W{1'b0}};
            for (i = 0; i < HW; i = i + 1) begin
                lst_word[i] <= {HA_W{1'b0}};
                lst_mask[i] <= {P{1'b0}};
            end
        end else begin
            out_valid <= 1'b0;
            acc_valid <= 1'b0;

            // ---------------- stage-2 spike list push
            if (p_op == Q_FIRE && (|lane_spk)) begin
                lst_word[lst_n] <= p_addr[HA_W-1:0];
                lst_mask[lst_n] <= lane_spk;
                lst_n           <= lst_n + 1'b1;
            end

            // ---------------- argmax compare stage (data of previous read)
            am_v <= 1'b0;
            if (am_v) begin
                acc_valid <= 1'b1;
                acc_idx   <= am_i;
                acc_val   <= am_val;
                if (am_i == 0 || $signed(am_val) > $signed(best_val)) begin
                    best_val <= am_val;
                    best_idx <= am_i;
                end
            end

            // ---------------- sequencer
            case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        if (rec_pending && in_op != OP_EOSAMPLE) begin
                            // recurrent contributions of step t-1 first
                            state  <= S_REC;
                            r_widx <= {WI_W{1'b0}};
                            l_idx  <= {LN_W{1'b0}};
                            l_word <= lst_word[0];
                            l_mask <= lst_mask[0];
                            rec_pending <= 1'b0;
                        end else begin
                            case (in_op)
                                OP_EVENT: begin
                                    state  <= S_INROW;
                                    r_widx <= {WI_W{1'b0}};
                                    r_base <= in_chan * HW;
                                end
                                OP_EOSTEP: begin
                                    state  <= S_FIRE;
                                    r_widx <= {WI_W{1'b0}};
                                    lst_n  <= {LN_W{1'b0}};
                                end
                                default: begin // end of sample
                                    state <= S_ARGMAX;
                                    a_idx <= {OC_W{1'b0}};
                                end
                            endcase
                        end
                    end
                end

                S_INROW: begin
                    if (row_last) begin
                        r_widx <= {WI_W{1'b0}};
                        if (inrow_take) begin
                            r_base <= in_chan * HW;
                        end else begin
                            state <= S_IDLE;
                        end
                    end else begin
                        r_widx <= r_widx + 1'b1;
                    end
                end

                S_REC, S_OSYN: begin
                    if (row_last) begin
                        r_widx <= {WI_W{1'b0}};
                        if (l_mask_next != {P{1'b0}}) begin
                            l_mask <= l_mask_next;
                        end else if (l_idx + 1'b1 == lst_n) begin
                            state <= (state == S_REC) ? S_IDLE : S_OLEAK;
                        end else begin
                            l_idx  <= l_idx + 1'b1;
                            l_word <= lst_word[l_idx + 1'b1];
                            l_mask <= lst_mask[l_idx + 1'b1];
                        end
                    end else begin
                        r_widx <= r_widx + 1'b1;
                    end
                end

                S_FIRE: begin
                    if (row_last) begin
                        r_widx <= {WI_W{1'b0}};
                        state  <= S_FDRAIN;
                    end else begin
                        r_widx <= r_widx + 1'b1;
                    end
                end

                S_FDRAIN: begin
                    // The last FIRE word is in stage 2 during this cycle: its
                    // spike-list push (above) lands at the end of this cycle,
                    // so lst_n does not yet count it. If it is the only word
                    // that fired, take it from the stage-2 bypass; testing
                    // lst_n alone skipped its readout synapses (found by the
                    // full-test-set conformance run, 2026-12-21).
                    r_widx <= {WI_W{1'b0}};
                    if (lst_n == {LN_W{1'b0}} && !(p_op == Q_FIRE && (|lane_spk))) begin
                        state <= S_OLEAK;
                    end else begin
                        state  <= S_OSYN;
                        l_idx  <= {LN_W{1'b0}};
                        if (lst_n == {LN_W{1'b0}}) begin
                            l_word <= p_addr[HA_W-1:0];
                            l_mask <= lane_spk;
                        end else begin
                            l_word <= lst_word[0];
                            l_mask <= lst_mask[0];
                        end
                    end
                end

                S_OLEAK: begin
                    if (row_last) begin
                        r_widx      <= {WI_W{1'b0}};
                        state       <= S_IDLE;
                        rec_pending <= (RECURRENT != 0) && (lst_n != {LN_W{1'b0}});
                    end else begin
                        r_widx <= r_widx + 1'b1;
                    end
                end

                S_ARGMAX: begin
                    // read issued this cycle (a_raddr = a_idx / P)
                    am_v <= 1'b1;
                    am_i <= a_idx;
                    if (a_idx == N_OUT - 1) begin
                        state <= S_ARGWAIT;
                    end else begin
                        a_idx <= a_idx + 1'b1;
                    end
                end

                S_ARGWAIT: begin
                    // last compare happens this cycle
                    state <= S_RESULT;
                end

                S_RESULT: begin
                    out_valid <= 1'b1;
                    out_class <= best_idx;
                    state     <= S_CLEAR;
                    r_widx    <= {WI_W{1'b0}};
                end

                S_CLEAR: begin
                    // state memories are zeroed by the write-back block
                    lst_n       <= {LN_W{1'b0}};
                    rec_pending <= 1'b0;
                    if (r_widx == NWMAX - 1) begin
                        r_widx <= {WI_W{1'b0}};
                        state  <= S_IDLE;
                    end else begin
                        r_widx <= r_widx + 1'b1;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
