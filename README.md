# motionMag

motionMag is a library for various implementations of motion magnfication algorithms.

> **Prerelease notice:** This library is a pre-release and is a work in progress. Certain parts are functional, see below, but most functionality is still under development. 

## Current status:
* The color magnification part of the algorithm presented in [Eulerian Video Magnification for Revealing Subtle Changes in the World](https://people.csail.mit.edu/mrub/papers/vidmag.pdf) exists as the function `wu12EulerianChroma`. Though it does not match the original entirely yet.

* Only .avi files are currently supported.

## Installation
As this library is in pre-release, the `--pre` flag is needed. 

`pip install --pre motionMag`

## Quick start

```python
import motionMag as mm

video, fps = mm.read_video("face.avi")
magnified = mm.wu12EulerianChroma(frames=video, alpha=50, level=4, fl=(50/60), fh=(60/60), sampling_rate=fps, chrom_attenuation=1)
mm.write_video(magnified, "face_mag.avi", fps)
```

Certain compression algorithms remove subtle changes and give worse magnification results. For a good video sample use [face.mp4](https://people.csail.mit.edu/mrub/evm/video/face.mp4), altough this video first has to be converted to .avi before usage.

## License & Patents


This library is for academic use and research only. Original implementaions are under different licenses, and some approaches are copyright protected or patented in certain jurisdictions.