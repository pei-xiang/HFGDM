clear;
clc;
close all;
tic;

%% load data
load abu-urban-1.mat; 
mask=map;
[m,n,b]=size(data);
ima=normalize(data);
images = reshape(ima, m, n, 1, []);

%% parameter
ow=9;
inw=7;

%% Diffusion model parameters
T = 1000;
beta = linspace(1e-4, 0.01, T);
alpha = 1 - beta;
alpha_bar = cumprod(alpha);
add_noise = @(image, t) sqrt(alpha_bar(t)) * image + sqrt(1 - alpha_bar(t)) * randn(size(image));

%% network
inputSize = [m, n, 1];
lgraph = layerGraph();
inputLayer = imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none');
lgraph = addLayers(lgraph, inputLayer);

% encoder
encoder_fc1 = fullyConnectedLayer(128, 'Name', 'encoder_fc1');
encoder_sigmoid1 = sigmoidLayer('Name', 'encoder_sigmoid1');
lgraph = addLayers(lgraph, encoder_fc1);
lgraph = addLayers(lgraph, encoder_sigmoid1);
lgraph = connectLayers(lgraph, 'input', 'encoder_fc1');
lgraph = connectLayers(lgraph, 'encoder_fc1', 'encoder_sigmoid1');

skip_fc1 = fullyConnectedLayer(128, 'Name', 'skip_fc1');
lgraph = addLayers(lgraph, skip_fc1);
lgraph = connectLayers(lgraph, 'encoder_sigmoid1', 'skip_fc1');

encoder_fc2 = fullyConnectedLayer(64, 'Name', 'encoder_fc2');
encoder_sigmoid2 = sigmoidLayer('Name', 'encoder_sigmoid2');
lgraph = addLayers(lgraph, encoder_fc2);
lgraph = addLayers(lgraph, encoder_sigmoid2);
lgraph = connectLayers(lgraph, 'encoder_sigmoid1', 'encoder_fc2');
lgraph = connectLayers(lgraph, 'encoder_fc2', 'encoder_sigmoid2');

skip_fc2 = fullyConnectedLayer(64, 'Name', 'skip_fc2');
lgraph = addLayers(lgraph, skip_fc2);
lgraph = connectLayers(lgraph, 'encoder_sigmoid2', 'skip_fc2');

encoder_fc3 = fullyConnectedLayer(32, 'Name', 'encoder_fc3');
encoder_sigmoid3 = sigmoidLayer('Name', 'encoder_sigmoid3');
lgraph = addLayers(lgraph, encoder_fc3);
lgraph = addLayers(lgraph, encoder_sigmoid3);
lgraph = connectLayers(lgraph, 'encoder_sigmoid2', 'encoder_fc3');
lgraph = connectLayers(lgraph, 'encoder_fc3', 'encoder_sigmoid3');

% decoder
decoder_fc1 = fullyConnectedLayer(64, 'Name', 'decoder_fc1');
decoder_sigmoid1 = sigmoidLayer('Name', 'decoder_sigmoid1');
lgraph = addLayers(lgraph, decoder_fc1);
lgraph = addLayers(lgraph, decoder_sigmoid1);
lgraph = connectLayers(lgraph, 'encoder_sigmoid3', 'decoder_fc1');
lgraph = connectLayers(lgraph, 'decoder_fc1', 'decoder_sigmoid1');

concat1 = concatenationLayer(1, 2, 'Name', 'concat1');
lgraph = addLayers(lgraph, concat1);
lgraph = connectLayers(lgraph, 'decoder_sigmoid1', 'concat1/in1');
lgraph = connectLayers(lgraph, 'skip_fc2', 'concat1/in2');

decoder_fc2 = fullyConnectedLayer(128, 'Name', 'decoder_fc2');
decoder_sigmoid2 = sigmoidLayer('Name', 'decoder_sigmoid2');
lgraph = addLayers(lgraph, decoder_fc2);
lgraph = addLayers(lgraph, decoder_sigmoid2);
lgraph = connectLayers(lgraph, 'concat1', 'decoder_fc2');
lgraph = connectLayers(lgraph, 'decoder_fc2', 'decoder_sigmoid2');

concat2 = concatenationLayer(1, 2, 'Name', 'concat2');
lgraph = addLayers(lgraph, concat2);
lgraph = connectLayers(lgraph, 'decoder_sigmoid2', 'concat2/in1');
lgraph = connectLayers(lgraph, 'skip_fc1', 'concat2/in2');

decoder_fc3 = fullyConnectedLayer(m*n, 'Name', 'decoder_fc3');
lgraph = addLayers(lgraph, decoder_fc3);
lgraph = connectLayers(lgraph, 'concat2', 'decoder_fc3');

% loss
lossLayer = combinedLossLayer(alpha, beta, T, 'combinedLoss');
lgraph = addLayers(lgraph, lossLayer);
lgraph = connectLayers(lgraph, 'decoder_fc3', 'combinedLoss');

figure;
plot(lgraph);
title('Network Architecture with Skip Connections');
%% Training Network
numEpochs = 50;
miniBatchSize = 10;
learningRate = 1e-4;

options = trainingOptions('adam', ... 
    'MaxEpochs', numEpochs, ...
    'MiniBatchSize', miniBatchSize, ...
    'InitialLearnRate', learningRate, ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'cpu', ...
    'Shuffle', 'every-epoch');

XTrain = [];
YTrain = [];
timeSteps = [];

for i = 1:size(images, 4)
    for yu = 1:10
        t = randi([1, T]);
        noisy_image = add_noise(images(:,:,:,i), t);
        XreLL1=waveletsothlowf(noisy_image,beta(t));       % WT
        XreLL2=waveletsothlowf(images(:,:,:,i),beta(t));   % WT
        XTrain = cat(4, XTrain, noisy_image.*XreLL1.*XreLL2);
        YTrain = cat(4, YTrain, noisy_image.*XreLL1.*XreLL2 - images(:,:,:,i));
        timeSteps = [timeSteps; t];
    end
end

YTrain = reshape(YTrain, 1, 1, m*n, []);
net = trainNetwork(XTrain, YTrain, lgraph, options);

%% generate image
[r1,r2]=PearsonCC(ima,ow,inw,m,n);   % spectral correlation
xehhh=sum(ima,3);
Gx = [-1, 0, 1; -2, 0, 2; -1, 0, 1];
Gy = [1, 2, 1; 0, 0, 0; -1, -2, -1];
edges_v = imfilter(xehhh, Gx, 'replicate');
edges_h = imfilter(xehhh, Gy, 'replicate');
ed = sqrt(edges_v.^2+edges_h.^2);
cc=exp(log(-r1+2)).*ed;

z = randn(m, n, 1);
for t = T:-1:1
    predicted_noise = predict(net, z, 'ExecutionEnvironment', 'cpu');
    predicted_noise = reshape(predicted_noise, [m, n, 1]);
    % update z
    z = (z+mat2gray(cc) - (1 - alpha(t))/sqrt(1-alpha_bar(t)) * predicted_noise) / sqrt(alpha(t));
    if t > 1
        z = z+mat2gray(cc)/ sqrt(1-alpha_bar(t)) + sqrt(beta(t)) * randn(size(z));
    end
    if t==500
        z = tvDenoise(z, 'lambda', 0.2, 'nIter', 3);
    end
end

%% detection result
figure;
imshow(mat2gray(z));
title('Generated Image');
bb=sum((data+z).^2,3);
gdm=mat2gray(bb);
figure;imshow(gdm);
toc;
det_map=reshape(gdm,m*n,1);
GT=reshape(mask,m*n,1);
mode_eq=1;
[AUC_D_F,AUC_D_tau,AUC_F_tau,AUC_TD,AUC_BS,AUC_SNPR,AUC_TDBS,AUC_ODP]=plot_3DROC(det_map,GT,mode_eq);


