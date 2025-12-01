module relu_int8 #(
  parameter int N = 1
) (
  input  types_pkg::qint8_t in_vec  [0:N-1],
  input  types_pkg::qint8_t zp,                 // threshold == zero_point
  output types_pkg::qint8_t out_vec [0:N-1]
);
  import types_pkg::*;
  genvar i;
  generate
    for (i = 0; i < N; i++) begin : G
      always_comb begin
        out_vec[i] = (in_vec[i] < zp) ? zp : in_vec[i];
      end
    end
  endgenerate
endmodule
