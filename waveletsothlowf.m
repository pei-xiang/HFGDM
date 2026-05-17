function X_rel=waveletsothlowf(data,beta)

[m,n,b]=size(data);
level = 4;
X_rel=zeros(m,n,b);
threshold_factor=1/(1+exp(-beta));  % Threshold factor
for i = 1:b
        img_channel = data(:, :, i);
        [C, S] = wavedec2(img_channel, 4, 'db4');
        start_idx = 1;
        C_thresh = C;
        for l = 1:level
            % Approximate coefficient
            h_start = start_idx + prod(S(1, :));
            h_end = h_start + prod(S(l+1, :)) - 1;
            if h_end > length(C)
                h_end = length(C);
            end
            h_coeffs = C(h_start:h_end);
            v_start = h_end + 1;
            v_end = v_start + prod(S(l+1, :)) - 1;
            if v_end > length(C)
                v_end = length(C);
            end
            v_coeffs = C(v_start:v_end);
            d_start = v_end + 1;
            d_end = d_start + prod(S(l+1, :)) - 1;
            if d_end > length(C)
                d_end = length(C);
            end
            d_coeffs = C(d_start:d_end);
            
            % Calculate threshold
            sigmah = median(abs(h_coeffs)) / 0.6745;
            h_thresh = threshold_factor * sigmah * sqrt(2 * log(m * n));
            sigmav = median(abs(v_coeffs)) / 0.6745;
            v_thresh = threshold_factor * sigmav * sqrt(2 * log(m * n));
            sigmad = median(abs(d_coeffs)) / 0.6745;
            d_thresh = threshold_factor * sigmad * sqrt(2 * log(m * n));
            
            % threshold processing
            h_coeffs_thresh = wthresh(h_coeffs, 'h', h_thresh);
            v_coeffs_thresh = wthresh(v_coeffs, 'h', v_thresh);
            d_coeffs_thresh = wthresh(d_coeffs, 'h', d_thresh);
            
            % store coefficient
            C_thresh(h_start:h_end) = h_coeffs_thresh;
            C_thresh(v_start:v_end) = v_coeffs_thresh;
            C_thresh(d_start:d_end) = d_coeffs_thresh;
            start_idx = d_end + 1;
        end
        
        % Reverse WT
        X_rel(:, :, i) = waverec2(C_thresh, S, 'db4');
end

end



