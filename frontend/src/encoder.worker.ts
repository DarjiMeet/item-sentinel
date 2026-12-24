// JPEG-encodes camera frames off the main thread. Several of these run in parallel so
// encoding never holds up reading the next frame (see camera.ts).
// crop: the part of the frame to send (sx, sy, sw, sh) and the size to send it at (w, h).
type Job = {
  seq: number;
  frame: VideoFrame;
  quality: number;
  crop: { sx: number; sy: number; sw: number; sh: number; w: number; h: number };
};

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<Job>) => void) | null;
  postMessage: (msg: unknown, transfer?: Transferable[]) => void;
};

let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;

scope.onmessage = async ({ data: { seq, frame, quality, crop } }) => {
  try {
    const { w, h } = crop;
    if (!canvas || canvas.width !== w || canvas.height !== h) {
      canvas = new OffscreenCanvas(w, h);
      ctx = canvas.getContext("2d");
    }
    ctx!.drawImage(frame, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, w, h);
    frame.close();
    const buf = await (await canvas.convertToBlob({ type: "image/jpeg", quality })).arrayBuffer();
    scope.postMessage({ seq, buf }, [buf]);
  } catch (e) {
    frame.close();
    scope.postMessage({ seq, error: String(e) });
  }
};
