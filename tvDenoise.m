function denoised = tvDenoise(image, varargin)
    p = inputParser;
    addParameter(p, 'lambda', 0.1, @isnumeric);
    addParameter(p, 'nIter', 5, @isnumeric);
    parse(p, varargin{:});

    denoised = image;
    lambda = p.Results.lambda;
   
    padded = padarray(image, [1 1], 'symmetric');
    denoised = padded;
    
    for iter = 1:p.Results.nIter
        [dx, dy] = gradient(denoised);
        denoised = denoised + lambda * del2(denoised) ...
                  - 0.1*(abs(dx) + abs(dy));
    end
    
    denoised = denoised(2:end-1, 2:end-1);
end