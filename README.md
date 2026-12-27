# Gesture Lighting

Gesture Lighting is a computer vision–based lighting control system that allows users to turn lights on and off simply by pointing at them.

Using a Raspberry Pi and stereo cameras, the system tracks arm movements in 3D space to determine which lamp the user is pointing toward. Holding a pointing gesture for 1.5 seconds toggles the selected lamp through a smart plug. Lowering the arm resets the system for the next command.

All image processing, gesture recognition, and lighting control run locally on the Raspberry Pi, eliminating the need for cloud services or voice commands.
