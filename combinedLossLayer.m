classdef combinedLossLayer < nnet.layer.RegressionLayer
    properties
        Alpha
        Beta
        T
    end
    
    methods
        function layer = combinedLossLayer(alpha, beta, T, name)
            layer.Name = name;
            layer.Description = 'Combined MSE and KL divergence loss';
            layer.Alpha = alpha;
            layer.Beta = beta;
            layer.T = T;
        end
        
        function loss = forwardLoss(layer, Y, YPred)
            % Y: true noise
            % YPred: Predicted noise
            
            % MSE
            mseLoss = mean((Y - YPred).^2, 'all');
            
            % KL divergence loss
            T_squared = layer.T.^2;
            Y_squared = Y.^2;
            epsilon = 1e-10;
            ratio = Y_squared ./ (T_squared + epsilon);
            klLoss = 0.5 * mean(ratio - log(ratio) - 1, 'all');

            % TV regularization
            [~,~,dz] = gradient(YPred);
            tvLoss = mean(abs(dz), 'all');
            
            % total loss
            loss = mseLoss + 0.01*klLoss + 0.1*tvLoss;
        end
    end
end