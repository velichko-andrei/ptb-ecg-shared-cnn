import numpy as np
# from matplotlib import pyplot as plt
# from PIL import Image
# import EntropyHub as EH
import antropy as ant

def get_2d_map_entropy(func,gray_img, KERNEL_SHAPE): # Создание энтропийных карт
    n_row = gray_img.shape[0] - (KERNEL_SHAPE[0] - 1)
    n_col = gray_img.shape[1] - (KERNEL_SHAPE[1] - 1)
    map_entropy = np.zeros((n_row, n_col), np.float64)
    prev_progress = 0.0
    for i in range(n_row):
        for j in range(n_col):
            cur_progress = 100*((i*n_col + j + 1) / (n_row*n_col))
            if cur_progress - prev_progress >= 1:
                prev_progress = cur_progress
                print(f"\rprogress: {int(cur_progress)} %", end="")
            w = gray_img[i:i + KERNEL_SHAPE[0], j:j + KERNEL_SHAPE[1]]
            map_entropy[i, j] =1-func(w)
    minn = map_entropy.min()
    maxx = map_entropy.max()
    map_entropy=((map_entropy - minn)*255/(maxx - minn)).astype(np.uint8)
    return map_entropy
    
def FuzEn2D(A):
    def gaussian(x, ro,n):    
        y = np.exp(-((x**n)/ro))
        return y
    m=1;tau=1;ro = 0.15*np.std(A)
    n=2
    NL,NW = A.shape
    NL=NL-m;NW=NW-m
    X1 = np.zeros((NL*NW,m,m))
    X2 = np.zeros((NL*NW,m+1,m+1))
    p = 0
    for ki in range(NL):        
        for ni in range(NW):
            Temp2 = A[ki:(m+1)*tau+ki:tau,ni:(m+1)*tau+ni:tau]
            Temp1 = Temp2[:-1,:-1]
            X1[p,:,:] = Temp1
            X2[p,:,:] = Temp2
            p += 1 
    Y1 = np.zeros(p-1)
    Y2 = np.zeros(p-1)        
    for k in range(p-1):
        Temp1 = gaussian(np.max(abs(X1[k+1:,:,:] - X1[k,:,:]),axis=(1,2)),ro,n)
        Y1[k] = np.sum(Temp1)        
        Temp2 = gaussian(np.max(abs(X2[k+1:,:,:] - X2[k,:,:]),axis=(1,2)),ro,n)
        Y2[k] = np.sum(Temp2)     
    Fuzz2D = np.log(sum(Y1)/sum(Y2))
    return Fuzz2D

def SVD(A):return ant.svd_entropy(A.reshape(-1))

def Sample2D(A):
    thresh=0.1
    m=1;tau=1
    NL,NW = A.shape
    NL=NL-m;NW=NW-m
    X1 = np.zeros((NL*NW,m,m))
    X2 = np.zeros((NL*NW,m+1,m+1))
    p = 0
    for ki in range(NL):        
        for ni in range(NW):
            Temp2 = A[ki:(m+1)*tau+ki:tau,ni:(m+1)*tau+ni:tau]
            Temp1 = Temp2[:-1,:-1]
            X1[p,:,:] = Temp1
            X2[p,:,:] = Temp2
            p += 1 
    Y1 = np.zeros(p-1)
    Y2 = np.zeros(p-1)        
    for k in range(p-1):
        Temp1 = np.max(abs(X1[k+1:,:,:] - X1[k,:,:]),axis=(1,2))
        Temp1=np.where(Temp1>thresh,0,1)
        Y1[k] = np.sum(Temp1)        
        Temp2 = np.max(abs(X2[k+1:,:,:] - X2[k,:,:]),axis=(1,2))
        Temp2=np.where(Temp2>thresh,0,1)
        Y2[k] = np.sum(Temp2)
        
    if (sum(Y2)==0) or (sum(Y1)==0): Sam2D = 0
    else: Sam2D=np.log(sum(Y1)/sum(Y2))
    
    return Sam2D
        