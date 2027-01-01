// 3-bit soft-decision repetition-3 FEC decoder (sums 3 consecutive 3-bit LLRs).
// Each rx_llr in 0..7 represents signed LLR (-3.5 .. +3.5); sum >= 11 decodes as 1.
module soft_rep3_dec (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    input  logic [2:0] rx_llr,
    output logic       out_valid,
    output logic       dec_bit
);
    logic [1:0] phase;
    logic [4:0] acc;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            phase     <= 2'd0;
            acc       <= 5'd0;
            out_valid <= 1'b0;
            dec_bit   <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            if (in_valid) begin
                if (phase == 2'd2) begin
                    phase     <= 2'd0;
                    acc       <= 5'd0;
                    out_valid <= 1'b1;
                    dec_bit   <= ((acc + {2'd0, rx_llr}) >= 5'd11);
                end else begin
                    phase <= phase + 2'd1;
                    acc   <= acc + {2'd0, rx_llr};
                end
            end
        end
    end
endmodule
