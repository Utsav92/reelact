# What is built, and what is not

## Works (exercised on the development Mac)
- Import with start offset, size/length cap; frame stepping; compare wipe; scene-cut markers.
- Text, click, box and brush selection; SAM 2 propagation, multiple persistent objects, point correction, auto-detect.
- Planner → editable plan → approve → render; follow-up instructions stack on accepted edits.
- Object/material replacement, removal, background replacement (generated or uploaded), restyle, recolour, grade,
  snow, rain, fog, depth of field, depth relight, grain, isolate; layer opacity and keyframes at apply time.
- Move/resize an object (the vacated area is reconstructed); generative scene expansion on export (e.g. 9:16 → 16:9).
- Undo, redo, version checkout, history.
- Live Preview over WebSocket with real FPS and latency.
- Depth, optical flow, segmentation and pose views; single-view point cloud; camera path; scene graph; action labels.
- Metrics: flow warping error, SSIM, preserved-region PSNR, CLIP alignment.
- Export: MP4/MOV presets, trim, PNG frame, mask zip, ProRes 4444 with alpha, depth, PLY, project and history JSON.

## Partly built or untested
- WearAct adapter: written, never run from ReelAct (WearAct is not installed).
- Live camera, live background upload, record-into-editor, replacement audio and the brush are covered by browser tests
  using a fake camera and synthetic clips. Replacement audio was also checked with synthesised speech in mp3, wav, m4a,
  flac, opus and aiff. **No physical webcam has been tried.**
- Live mode searches for a lost object by picture match, last position and (for text selections) the detector, and
  accepts it by colour and size. An object that changes a lot while hidden will not be found, and a look-alike can be
  picked up instead. It shows "searching" until you select something else.
- The brush paints the mask on that frame. On other frames SAM 2 tracks what it thinks the painted thing is: paint the
  whole object for steady results, because a partial stroke tends to spread to the rest of it.
- Timeline shows edit layers and mask tracks; it is not a multitrack editor (one video, one audio).
- Object insertion only works inside an existing selection.

## Not built
Live generative mode; garment deformation or interaction (opening a jacket); face/hand landmarks; human parsing;
body mesh; V-JEPA; Gaussian splatting; multi-view reconstruction; semantic scene graph beyond geometry; cloud GPU
backend; 8-bit diffusion; LPIPS/FVD; reflection refinement; contact-shadow synthesis; Blender/Unreal integration.

## Quality limits
- Restyle redraws every frame separately: faces come out as a different-looking person at any strength, and small
  details can change between frames. Strengths of 0.4 to 0.5 behave much alike with the 4-step model.
- Depth of field focuses on the nearer part of the middle of the picture unless you set focus or select an object.
- Scene expansion generates one still surround per shot; things moving out of frame do not continue into it, and
  the join with the original picture is visible.
- A moved object keeps its original lighting and leaves no new contact shadow. If the space behind it is never visible
  in the clip (a large, mostly still subject), a faint ghost or blob remains.
- SD-Turbo is an image model. Per-frame edits follow motion but fine details (zips, seams) change between frames.
- Removal is only clean where the background is visible in some frame or is simple.
- Background replacement is a matte composite; hair edges and lighting match are imperfect.
- Metrics measure stability and preservation, not whether an edit is right: an early broken jacket render passed them.

## Safety
Edits to people need a consent tick (label-based check, so not airtight). Nude, sexual and face-swap prompts are
refused by a keyword filter, which is also not airtight. Exports carry an "AI-edited" label by default.
