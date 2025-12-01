module cnn_top (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t img_in [0:model_params_pkg::IN_H*model_params_pkg::IN_W*model_params_pkg::IN_C-1],
  output logic done,
  output logic [3:0] pred,
  output types_pkg::qint8_t logits [0:model_params_pkg::DENSE_OUT-1]
);
  import types_pkg::*;
  import model_params_pkg::*;

  qint8_t a0 [0:C0_H*C0_W*CONV0_OUT_C-1];
  qint8_t p0 [0:P0_H*P0_W*CONV0_OUT_C-1];
  qint8_t a1 [0:C1_H*C1_W*CONV1_OUT_C-1];
  qint8_t p1 [0:P1_H*P1_W*CONV1_OUT_C-1];

  // Flatten: p1 is already contiguous: [P1_H,P1_W,CONV1_OUT_C] => FLAT_LEN
  qint8_t flat [0:FLAT_LEN-1];
  genvar i;
  generate
    for (i = 0; i < FLAT_LEN; i++) begin : GF
      assign flat[i] = p1[i];
    end
  endgenerate

  logic s0, d0, s1, d1, s2, d2, s3, d3, s4, d4;

  conv0 u0(.clk(clk), .rst_n(rst_n), .start(s0), .in_mem(img_in), .out_mem(a0), .done(d0));
  pool0 u1(.clk(clk), .rst_n(rst_n), .start(s1), .in_mem(a0), .out_mem(p0), .done(d1));
  conv1 u2(.clk(clk), .rst_n(rst_n), .start(s2), .in_mem(p0), .out_mem(a1), .done(d2));
  pool1 u3(.clk(clk), .rst_n(rst_n), .start(s3), .in_mem(a1), .out_mem(p1), .done(d3));
  dense0 u4(.clk(clk), .rst_n(rst_n), .start(s4), .in_vec(flat), .logits(logits), .pred(pred), .done(d4));

  typedef enum logic [2:0] {T_IDLE, T0, T1, T2, T3, T4, T_DONE} st_t;
  st_t st;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= T_IDLE;
      done <= 1'b0;
      s0 <= 1'b0; s1 <= 1'b0; s2 <= 1'b0; s3 <= 1'b0; s4 <= 1'b0;
    end else begin
      done <= 1'b0;
      s0 <= 1'b0; s1 <= 1'b0; s2 <= 1'b0; s3 <= 1'b0; s4 <= 1'b0;

      case (st)
        T_IDLE: if (start) begin s0 <= 1'b1; st <= T0; end
        T0: if (d0) begin s1 <= 1'b1; st <= T1; end
        T1: if (d1) begin s2 <= 1'b1; st <= T2; end
        T2: if (d2) begin s3 <= 1'b1; st <= T3; end
        T3: if (d3) begin s4 <= 1'b1; st <= T4; end
        T4: if (d4) st <= T_DONE;
        T_DONE: begin done <= 1'b1; st <= T_IDLE; end
      endcase
    end
  end
endmodule
