// A classic worker allows the MediaPipe runtime to use importScripts for its WASM bridge.
let detector
async function load() {
  const { FaceLandmarker, FilesetResolver } = await import('/vision/vision_bundle.mjs')
  const files = await FilesetResolver.forVisionTasks('/vision')
  detector = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/vision/face_landmarker.task', delegate: 'CPU' },
    runningMode: 'VIDEO', numFaces: 2,
    minFaceDetectionConfidence: .65, minTrackingConfidence: .65, minFacePresenceConfidence: .65
  })
  postMessage({ready:true})
}
load().catch(() => postMessage({error:true}))

onmessage = ({data:{frame, time}}) => {
  try {
    const faces = detector.detectForVideo(frame, time).faceLandmarks
    let eyes = null, gaze = null, pose = null
    if (faces.length === 1) {
      const points = faces[0]
      const distance = (i,j) => Math.hypot((points[i].x-points[j].x)*frame.width,
                                            (points[i].y-points[j].y)*frame.height)
      const left = distance(33,133), right = distance(362,263)
      const inside = [33,133,362,263,159,145,386,374].every(i =>
        points[i].x > .02 && points[i].x < .98 && points[i].y > .02 && points[i].y < .98)
      if (inside && Math.min(left,right) >= 18 && Math.min(left,right)/Math.max(left,right) > .65) {
        eyes = [distance(159,145)/left, distance(386,374)/right]
        // Project each iris ring onto its own eye axis and normal, in eye widths.
        const iris = (a,b,start) => {
          const dx = (points[b].x-points[a].x)*frame.width
          const dy = (points[b].y-points[a].y)*frame.height
          const ring = points.slice(start,start+4)
          if (ring.length !== 4) return null
          const offset = axis => ring.reduce((s,p) => s+p[axis]/4,0) - (points[a][axis]+points[b][axis])/2
          const x = offset('x')*frame.width, y = offset('y')*frame.height
          const norm = dx*dx + dy*dy
          return [(x*dx+y*dy)/norm, (y*dx-x*dy)/norm]
        }
        const one = iris(33,133,469), two = iris(362,263,474)
        if (one && two && Math.hypot(one[0]-two[0],one[1]-two[1]) < .19) {
          gaze = one.map((x,i) => (x+two[i])/2)
        }
        const width = distance(33,263)
        pose = [points[1].x,points[1].y*frame.height/frame.width,width/frame.width,
          (points[263].y-points[33].y)*frame.height/width,distance(33,1)/width]
      }
    }
    postMessage({time,eyes,gaze,pose})
  } catch {
    postMessage({error:true})
  } finally {
    frame.close()
  }
}
