# SimpleMOC serial reference

This port retains the original FP32 data, constants, source coefficients,
seed 2 random streams, persistent state and requested segment/repetition loops.
The benchmark's interior interpolation sign and independent `mu2` placeholder
are retained. This is a transport kernel on those constructed polynomial
coefficients; it is not a complete reactor geometry model.

Two inherited transcription errors are corrected using the authors' paper,
*SimpleMOC – A Performance Abstraction for 3D MOC*, section 2.3:

- Equation 6 divides the entire quadratic numerator by the cross-section cubed.
- Equation 9 includes one half in the linear-source flux contribution.

For optical thickness `0 <= tau <= 1/4`, the same documented integrals use a
sixteen-term series to avoid cancellation. All operations remain FP32. Zero
cross-section uses the unique continuous integral limit. The remaining range
uses the corrected original closed expressions. The original VERIFY absolute
state bound remains 0.1; VERIFY still forces one segment and repetition.

Primary paper: https://hdl.handle.net/1721.1/110238
