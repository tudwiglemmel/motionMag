from __future__ import annotations
import numpy as np
import skimage
from skimage.transform import pyramid_gaussian
import cv2
from itertools import islice

def wu12EulerianSpatialIIR(frames: np.ndarray, alpha: float, lambda_c: float, r1: float, f2: float, chrom_attenuation, sampling_rate: float)-> np.ndarray:

    #get each laplacian pyramid spatial frequency band via skimage.transform.pyramid_laplacian(temp[:,:,0]))
    # send each band and channel through ideal_bandpass_filter

    #outframes = np.zeros(frames.shape)

    dataholder = np.zeros((8,) + frames.shape).astype(np.float32) # 8 levels, 300 frames, 380 height...

    for level in range(8):
        for frameidx in range(frames.shape[0]):
            for channelidx in range(frames.shape[3]):

                gen = skimage.transform.pyramid_laplacian(frames[frameidx,:,:,channelidx])
                for i in range(0,level+1):
                    valuetoappend = next(gen)

                # print(valuetoappend.shape)
                # print(dataholder[level,frameidx,:,:,channelidx].shape)

                dataholder[level,frameidx,:,:,channelidx] = skimage.transform.resize(valuetoappend, (frames.shape[1], frames.shape[2]))
            print("done with: channel", channelidx, " frameidx: ", frameidx, " level: ", level)

    for levelidx in range(dataholder.shape[0]):
        dataholder[levelidx,:,:,:,:] = ideal_bandpass_filter(dataholder[levelidx,:,:,:,:], r1, f2, sampling_rate)

    dataholder[:,:,:,:,0] *= alpha
    dataholder[:,:,:,:,1] *= (alpha * chrom_attenuation)
    dataholder[:,:,:,:,2] *= (alpha * chrom_attenuation)

    def reconstruct_laplacian_pyramid(layers):
        current = layers[-1].astype(np.float32)
        for layer in layers[-2::-1]:
            target_size = (layer.shape[1], layer.shape[0])
            expanded = cv2.pyrUp(current, dstsize=target_size)
            current = layer.astype(np.float32) + expanded
        return current

    for frameidx in range(frames.shape[0]):
        for channelidx in range(frames.shape[4]):
            frames[frameidx,:,:,channelidx] = reconstruct_laplacian_pyramid(dataholder[:,frameidx,:,:,channelidx])
        
    return frames

def wu12EulerianSpatialIIR3(frames: np.ndarray, alpha: float, lambda_c: float, fl: float, fh: float, sampling_rate: float, chrom_attenuation)-> np.ndarray:
    # iterate level by level, 8 levels/octaves
    # get all frames at that level
    # temporally bandpass all frames at that level
    frames = frames.copy()

    #build datastructure
    levels = 8
    pyramid = [] #contains 4d numpy array of various sizes
    for levelidx in range(0, levels):
        pyramid.append(np.ndarray(shape=(frames.shape[0], frames.shape[1]//(2**levelidx), frames.shape[2]//(2**levelidx), frames.shape[3]), dtype=np.float32))

    #build pyramid
    for levelidx in range(levels):
        for frameidx in range(frames.shape[0]):
            #laplacian pyramid = level - blurredlevel
            pyramid[levelidx][frameidx] = cv2.resize(buildcertainlaplacianpyramidlevel(frame=frames[frameidx], level=levelidx), (pyramid[levelidx][frameidx].shape[1], pyramid[levelidx][frameidx].shape[0]))

    #temporally filter pyramid
    for levelidx in range(levels):
        pyramid[levelidx] = ideal_bandpass_filter(pyramid[levelidx], fl, fh, sampling_rate)

    #magnify
    #TODO: fix magnification amount at different levels bug
    delta = lambda_c/8/(1+alpha)

    vidHeight = frames.shape[1]
    vidWidth = frames.shape[1]
    lambda_val = ((vidHeight ** 2 + vidWidth ** 2) ** 0.5) / 3
    #currAlpha = ( (lambda_val/delta) / 8) - 1

    for levelidx in range(levels, 0, -1):
        print(levelidx)
        currAlpha = ( (lambda_val/delta) / 8) - 1
        if (levelidx == levels) or (levelidx == 0):
            pass
        elif (currAlpha > alpha):
            pyramid[levelidx][...,0] *= alpha
            pyramid[levelidx][...,1] *= (alpha * chrom_attenuation)
            pyramid[levelidx][...,2] *= (alpha * chrom_attenuation)
        else:
            pyramid[levelidx][...,0] *= currAlpha
            pyramid[levelidx][...,1] *= (currAlpha * chrom_attenuation)
            pyramid[levelidx][...,2] *= (currAlpha * chrom_attenuation)

        lambda_val = lambda_val//2
        
    #add back to original image
    #test = np.zeros(frames.shape, np.float32)
    for levelidx in range(levels):
        for frameidx in range(frames.shape[0]):
            print(frameidx)
            frames[frameidx] += cv2.resize(pyramid[levelidx][frameidx], (frames.shape[2], frames.shape[1]))

    return frames

def buildcertainlaplacianpyramidlevel(frame: np.ndarray, level: int):

    pyramid = [frame]
    for levelidx in range(1, level+2, 1): # +2 because python excludes max and bcs laplacian needs one level extra
        pyramid.append(cv2.pyrDown(pyramid[levelidx-1]))
  
    returnframe = pyramid[level] -  cv2.pyrUp(pyramid[level+1], dstsize=(pyramid[level].shape[1],pyramid[level].shape[0]))

    return returnframe

def wu12EulerianSpatialIIR2(frames: np.ndarray, alpha: float, lambda_c: float, r1: float, f2: float, chrom_attenuation, sampling_rate: float)-> np.ndarray:
    #input is YIQ

    #make check for 0 to 255 size, downscale if true

    # extract video info
    vid_height = frames.shape[1]
    vid_width = frames.shape[2]
    channels = frames.shape[3]
    fr = sampling_rate
    vidlen = frames.shape[0]

    temp = np.zeros(frames.shape).astype(np.uint8)
    start_index = 1
    end_index = vidlen-10

    #first frame
    # frames in yiq, 0 to 1 scale
    temp = frames[0]

    pyr, pyrsize = list(skimage.transform.pyramid_laplacian(temp[:,:,0]))

    for i in range(0,end_index):

        temp = frames[i]


    pass


def wu12EulerianChroma(frames: np.ndarray, alpha: float, level: int, fl: float, fh: float,  sampling_rate: float, chrom_attenuation: float) -> np.ndarray:
    '''
    Color magnification based on https://people.csail.mit.edu/mrub/papers/vidmag.pdf
    Args:
        frames: Videoframes array with shape of T (frames), h (height), w(width) and c(color)
    '''
    
    # color magnification
    frames = frames.copy().astype(np.float32)

    # make gaussian blur stack, one blurred image per frame
    gaussian_down_stack_frames = gaussian_down_stack(frames, level=level)

    # perform temporal filtering on blurred stack
    filtered_stack = ideal_bandpass_filter(gaussian_down_stack_frames, fl, fh, samplingRate=sampling_rate)

    # amplify
    # channel zero is brightness
    filtered_stack[...,0] *= alpha
    filtered_stack[...,1] *= (alpha * chrom_attenuation)
    filtered_stack[...,2] *= (alpha * chrom_attenuation)

    # resize filtered_stack to frames size
    filtered_resized_stack = np.zeros(frames.shape, dtype=np.float32)

    for frameidx in range(filtered_stack.shape[0]):
        filtered_resized_stack[frameidx] = cv2.resize(filtered_stack[frameidx], dsize=(frames.shape[2],frames.shape[1]), interpolation=cv2.INTER_CUBIC)

    # add back to original frames
    frames += filtered_resized_stack

    return frames

def gaussian_down_stack(frames: np.ndarray, level: int):

    outputframes = np.zeros((frames.shape[0], int(frames.shape[1]/2**level), int(frames.shape[2]/2**level), frames.shape[3]))
    for frameidx in range(frames.shape[0]):
        #frame by frame
        outputframes[frameidx] = tuple(pyramid_gaussian(frames[frameidx], max_layer=level, channel_axis=-1))[-1]

    return outputframes

def ideal_bandpass_filter(frames: np.ndarray, wl: float, wh: float, samplingRate: float):

    # for each color channel for each pixel, get the value across the all frames
    
    n = frames.shape[0]

    freq = np.array(range(1, n+1))
    freq = (freq-1)/n*samplingRate;

    mask = (freq > wl) & (freq < wh)

    for colorchannel in range(frames.shape[3]):
        for pixelX in range(frames.shape[2]):
            for pixelY in range(frames.shape[1]):
                
                #contiuous brightness value for each channel over time

                F = np.fft.fft(frames[:,pixelY,pixelX,colorchannel])
                
                F[~mask] = 0
                
                # change channel value to filtered one
                frames[:,pixelY,pixelX,colorchannel] = np.real(np.fft.ifft(F))
                
    return frames