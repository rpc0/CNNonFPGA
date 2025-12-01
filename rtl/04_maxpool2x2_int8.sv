module maxpool2x2_int8 #(
  parameter int H = 4,
  parameter int W = 4,
  parameter int C = 1
) (
  input  logic clk,
  input  logic rst_n,
  input  logic start, // pulse
  input  types_pkg::qint8_t in_mem  [0:H*W*C-1],
  output types_pkg::qint8_t out_mem [0:(H/2)*(W/2)*C-1],
  output logic done
);
  import types_pkg::*;

  localparam int OH = H/2;
  localparam int OW = W/2;

  function automatic int in_idx(int y, int x, int c);
    return ((y*W + x) * C + c);
  endfunction
  function automatic int out_idx(int y, int x, int c);
    return ((y*OW + x) * C + c);
  endfunction

  typedef enum logic [1:0] {S_IDLE, S_RUN, S_DONE} state_t;
  state_t st;
  int oy, ox, oc;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0;
      oy <= 0; ox <= 0; oc <= 0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: begin
          if (start) begin
            oy <= 0; ox <= 0; oc <= 0;
            st <= S_RUN;
          end
        end

        S_RUN: begin
          qint8_t m, v0, v1, v2, v3;
          int iy = 2*oy;
          int ix = 2*ox;

          v0 = in_mem[in_idx(iy,   ix,   oc)];
          v1 = in_mem[in_idx(iy,   ix+1, oc)];
          v2 = in_mem[in_idx(iy+1, ix,   oc)];
          v3 = in_mem[in_idx(iy+1, ix+1, oc)];

          m = v0;
          if (v1 > m) m = v1;
          if (v2 > m) m = v2;
          if (v3 > m) m = v3;

          out_mem[out_idx(oy, ox, oc)] <= m;

          if (oc == C-1) begin
            oc <= 0;
            if (ox == OW-1) begin
              ox <= 0;
              if (oy == OH-1) st <= S_DONE;
              else oy <= oy + 1;
            end else ox <= ox + 1;
          end else oc <= oc + 1;
        end

        S_DONE: begin
          done <= 1'b1;
          st <= S_IDLE;
        end
      endcase
    end
  end
endmodule
