.section .rodata
.balign 64
.global graph
graph:
.incbin "net.param.bin"
.balign 64
.global weights
weights:
.incbin "../../models/nanodet_plus_m_320.ncnn.bin"
.balign 64
.global scene
scene:
.incbin "frame.rgb"
.section .note.GNU-stack,"",%progbits
