
class Video:
    '''
    Reference to videofile
    Calls to magnification functions as loop with input being rolling window. Function wrappers.
    vid.save(str: filename)
    '''
    float: fps
    str: filename

    def save(str: filename):
        pass

    def euler2012mag(magPhase , fl, fh,fs, outDir, varargin):
        '''
        load relevant frames, send to actual implementation
        returned output is saved to disk or passed into other processing functions.
        '''
        pass

    def frequency_detect():
        '''
        Outputs a graph with x being the frequencies ranging from lowest freq up to the max frequency found. 
        Y is either amplitude of each signal (how strong the flicker is) or how much surface area flickers
        inside that frequency.

        Load entire video into memory (necessary as no sliding window size can be determined cause lowest is unkown)
        Find value for each frequency. Either display as video average or frame dependent. 
        '''
        pass