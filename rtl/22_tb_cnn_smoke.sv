module tb_cnn_smoke;
  import types_pkg::*;
  import model_params_pkg::*;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, start, done;
  logic [3:0] pred;
  qint8_t logits[0:DENSE_OUT-1];

  qint8_t img_in[0:IN_H*IN_W*IN_C-1];

  qint8_t tv_images [0:(N_TEST*IN_H*IN_W)-1];
  logic [7:0] tv_labels [0:N_TEST-1];
  qint8_t tv_logits [0:(N_TEST*DENSE_OUT)-1];
  logic [7:0] tv_preds  [0:N_TEST-1];

  cnn_top dut(
    .clk(clk), .rst_n(rst_n), .start(start),
    .img_in(img_in),
    .done(done), .pred(pred), .logits(logits)
  );

  function automatic int img_base(int i); return i*(IN_H*IN_W); endfunction
  function automatic int log_base(int i); return i*(DENSE_OUT); endfunction

  // Vivado-friendly up-front decls
  integer pass, fail;
  integer i, p, k;
  bit logits_ok;
  integer exp_pred, exp_lbl;

  // watchdog
  longint unsigned cyc;
  localparam longint unsigned MAX_CYCLES = 50_000_000; // big safety net

  always @(posedge clk) begin
    if (!rst_n) cyc <= 0;
    else begin
      cyc <= cyc + 1;
      if (cyc > MAX_CYCLES) begin
        $display("[WATCHDOG] exceeded MAX_CYCLES=%0d", MAX_CYCLES);
        $fatal(1, "Simulation timeout");
      end
    end
  end

  initial begin
    $readmemh(TV_IMAGES_MEMH, tv_images);
    $readmemh(TV_LABELS_MEMH, tv_labels);
    $readmemh(TV_LOGITS_MEMH, tv_logits);
    $readmemh(TV_PREDS_MEMH, tv_preds);

    rst_n = 0; start = 0;
    repeat(5) @(posedge clk);
    rst_n = 1;

    pass = 0;
    fail = 0;

    for (i = 0; i < N_TEST; i = i + 1) begin
      for (p = 0; p < IN_H*IN_W; p = p + 1)
        img_in[p] = tv_images[img_base(i) + p];

      @(posedge clk); start <= 1;
      @(posedge clk); start <= 0;

      wait(done);
      @(posedge clk);

      logits_ok = 1'b1;
      for (k = 0; k < DENSE_OUT; k = k + 1) begin
        if (logits[k] !== tv_logits[log_base(i) + k])
          logits_ok = 1'b0;
      end

      exp_pred = tv_preds[i];
      exp_lbl  = tv_labels[i];

      if (logits_ok && (pred === exp_pred[3:0])) begin
        pass = pass + 1;
        $display("[PASS] i=%0d lbl=%0d pred=%0d", i, exp_lbl, pred);
      end else begin
        fail = fail + 1;
        $display("[FAIL] i=%0d lbl=%0d pred_got=%0d pred_exp=%0d logits_ok=%0d",
                 i, exp_lbl, pred, exp_pred, logits_ok);
      end
    end

    $display("RESULT pass=%0d fail=%0d", pass, fail);
    if (fail != 0) $fatal(1, "cnn smoke failed");
    $finish;
  end
endmodule
