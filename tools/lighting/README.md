# Offscreen lighting diagnostics

The sheng workspace entry point is `.zcode/scripts/metal4-tests.py lighting`.
It compiles light.metal once with Metal 4.0 and fast math disabled. It builds
light.mm for arm64 and arm64e. The executable takes classic or metal4 followed
by the ordered names in compare.py. Each file is one 32 by 32 RGBA16Float
frame in little endian order. Both modes share the traditional pipeline state
creation API so that the command submission and binding interfaces can be
compared separately. No drawable or game assets are needed.

The Mac classic output is a reference for this specific setup. The absolute
0.003 screen is a triage threshold. Inspect raw errors and pixel coordinates
before interpreting a result. Cube face ties and storage conversion need
separate controls. A nonzero exit is expected for detected differences.
The paired row compares the tablet backends exactly by decoded value.

The tablet process matrix includes default settings and three diagnostic
variants. optout disables subnormal chain promotion, nowiden disables division
widening and both disables both. These overrides are scoped to the probes.
The both variant can produce nonfinite values. Never use it as a workaround.

edge16 contains a smooth transition in red and hard comparisons in green and
blue. edgeNormal removes the subnormal scale. edgeRef uses FP32 arithmetic
with explicitly rounded units. rounding observes the encoded product of a
half multiplication, bitsNormal exercises ordinary half encoding and
bitsDirect constructs subnormal half values from integer bits. A difference
in these synthetic shaders cannot identify a game shader without further
evidence.

The native mode also builds PSOs using MTL4Compiler. The gbuffer draw stores
normals and materials to separate attachments. The cloth draw samples those
attachments and evaluates GGX lighting, then bloom applies a neighborhood
filter and tone mapping. These are serial draws with completed submissions
between passes. feedback uses two draws in a single encoder. gridBits and
gridEdge exercise an MSL equivalent of the subnormal product correction.
Only an actual candidate driver can validate compiled A740 code on device.

The optional inspect.cpp tool uses the existing compiler C ABI for offline
fragment and compute compilation. It uses the A740 single-sample Tier 2
configuration without per-draw specialization or linked functions. Keep input
libraries and generated dumps outside the checkout. The workspace lighting
entry point accepts a private directory via --samples and reports compilation
failures separately from the AIR unit suite.
