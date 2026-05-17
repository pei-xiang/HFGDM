function [fa,fi] = PearsonCC( input_args,outwindow,innerwindow,a1,b1)

image=input_args ;
% % padding avoid edges
[m,n,b]=size(image);
img = zeros(3*m, 3*n, b);
img(m+1:2*m, n+1:2*n, :) = image;
img(m+1:2*m, 1:n, :) = image(:, n:-1:1, :);
img(m+1:2*m, 2*n+1:3*n, :) = image(:, n:-1:1, :);
img(1:m, :, :) = img(2*m:-1:(m+1), :, :);
img(2*m+1:3*m, :, :) = img(2*m:-1:(m+1), :, :);
a=outwindow;
b=innerwindow;
DImage=double(img);
[~,~,D]=size(DImage);
fa=zeros(a1,b1);
fi=zeros(a1,b1);
siz=a;
subLocalorOuterImage=zeros(siz,siz,D);
xf=zeros(siz,siz);
for j=1+a1:2*a1
    for k=1+b1:2*b1
        subLocalorOuterImage(:,:,:)=DImage(j-(a-1)/2:j+(a-1)/2,k-(a-1)/2:k+(a-1)/2,:);
        curPixel=DImage(j,k,:);
        pt=reshape(curPixel,1,D)';
        ptj=(sum(pt))/D;
        for ii=1:siz
            for jj=1:siz
                if (ii > (a-b)/2 && ii<=(a+b)/2) && (jj > (a-b)/2 && jj <= (a+b)/2)
                    continue;
                end
                pixel = subLocalorOuterImage(ii,jj,:);
                op= reshape(pixel,1,D)'; 
                opj=(sum(op))/D;
                fz=sum((pt-ptj).*(op-opj));
                fm=sqrt(sum((pt-ptj).^2)*sum((op-opj).^2));
                xf(ii,jj)=fz/fm;
            end
        end
        fa(j-a1,k-b1)= max(max(xf));
        nz=find(xf~=0);
        fi(j-a1,k-b1)= min(xf(nz));
    end
end
end
