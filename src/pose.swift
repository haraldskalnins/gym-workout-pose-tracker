import Foundation
import AVFoundation
import Vision
import CoreMedia
import ImageIO
import CoreML

if CommandLine.arguments.count != 3 && CommandLine.arguments.count != 4 {
    fputs("Usage: pose VIDEO SAMPLE_FPS [2d]\n", stderr)
    exit(2)
}
let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
let fps = Double(CommandLine.arguments[2]) ?? 0
let use3D = CommandLine.arguments.last != "2d"
guard CommandLine.arguments[2] == "image" || fps > 0 else {
    fputs("Sample rate must be positive.\n", stderr)
    exit(2)
}
if CommandLine.arguments[2] == "image" {
    do {
        guard let source = CGImageSourceCreateWithURL(videoURL as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: 1600
              ] as CFDictionary) else {
            throw NSError(domain: "Pose image", code: 1)
        }
        try emitPose(VNImageRequestHandler(cgImage: image, orientation: .up),
                     Double(image.width), Double(image.height), 0)
        exit(0)
    } catch {
        fputs("Image processing failed: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
let asset = AVURLAsset(url: videoURL)
do {
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        fputs("No video track found.\n", stderr)
        exit(1)
    }
    let reader = try AVAssetReader(asset: asset)
    let duration = try await asset.load(.duration).seconds
    if duration.isFinite && duration > 0 {
        try emitJSON(["duration": duration])
    }
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    ])
    guard reader.canAdd(output) else { throw NSError(domain: "Pose", code: 1) }
    let transform = try await track.load(.preferredTransform)
    let orientation: CGImagePropertyOrientation
    if transform.a == 0 && transform.b == 1 && transform.c == -1 && transform.d == 0 { orientation = .right }
    else if transform.a == 0 && transform.b == -1 && transform.c == 1 && transform.d == 0 { orientation = .left }
    else if transform.a == 0 && transform.b == 1 && transform.c == 1 && transform.d == 0 { orientation = .leftMirrored }
    else if transform.a == 0 && transform.b == -1 && transform.c == -1 && transform.d == 0 { orientation = .rightMirrored }
    else if transform.a == -1 && transform.d == -1 { orientation = .down }
    else if transform.a == -1 && transform.d == 1 { orientation = .upMirrored }
    else if transform.a == 1 && transform.d == -1 { orientation = .downMirrored }
    else { orientation = .up }
    var nextTime = 0.0
    func process(_ sample: CMSampleBuffer) throws {
        let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds
        guard time.isFinite, time >= nextTime, let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        nextTime = time + 1.0 / fps
        let rotated = orientation == .left || orientation == .right || orientation == .leftMirrored || orientation == .rightMirrored
        let width = Double(rotated ? CVPixelBufferGetHeight(buffer) : CVPixelBufferGetWidth(buffer))
        let height = Double(rotated ? CVPixelBufferGetWidth(buffer) : CVPixelBufferGetHeight(buffer))
        try emitPose(VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation),
                     width, height, time)
    }
    if #available(macOS 27.0, *) {
        let provider = reader.outputProvider(for: output)
        try reader.start()
        while let sample = try await provider.next() {
            try sample.withUnsafeSampleBuffer { try process($0) }
        }
    } else {
        try readLegacy(reader, output, process)
    }
    if reader.status == .failed { throw reader.error ?? NSError(domain: "Pose", code: 3) }
} catch {
    fputs("Video processing failed: \(error.localizedDescription)\n", stderr)
    exit(1)
}

@available(macOS, introduced: 12.0, deprecated: 27.0)
func readLegacy(_ reader: AVAssetReader, _ output: AVAssetReaderTrackOutput,
                _ process: (CMSampleBuffer) throws -> Void) throws {
    output.alwaysCopiesSampleData = false
    reader.add(output)
    guard reader.startReading() else { throw reader.error ?? NSError(domain: "Pose", code: 2) }
    while let sample = output.copyNextSampleBuffer() {
        try process(sample)
    }
}

func emitJSON(_ value: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: value)
    FileHandle.standardOutput.write(data + Data([10]))
}

func performPose(_ handler: VNImageRequestHandler, _ request: VNRequest) throws -> String {
    if #available(macOS 14.0, *) {
        if let devices = try? request.supportedComputeStageDevices[.main] {
            for device in devices {
                if case .neuralEngine = device {
                    request.setComputeDevice(device, for: .main)
                    do { try handler.perform([request]); return "Apple Neural Engine" }
                    catch { request.setComputeDevice(nil, for: .main) }
                }
            }
            for device in devices {
                if case .gpu = device {
                    request.setComputeDevice(device, for: .main)
                    do { try handler.perform([request]); return "Apple GPU (Metal)" }
                    catch { request.setComputeDevice(nil, for: .main) }
                }
            }
        }
    }
    try handler.perform([request])
    return "Apple Vision (automatic)"
}

func emitPose(_ handler: VNImageRequestHandler, _ width: Double, _ height: Double, _ time: Double) throws {
    let request = VNDetectHumanBodyPoseRequest()
    var backends = [try performPose(handler, request)]
    let scale = max(width, height)
    var joints: [String: [Double]] = [:]
    if let observation = request.results?.first {
        let points = try observation.recognizedPoints(.all)
        let names: [(String, VNHumanBodyPoseObservation.JointName)] = [
            ("nose", .nose), ("neck", .neck), ("root", .root),
            ("leftShoulder", .leftShoulder), ("rightShoulder", .rightShoulder),
            ("leftElbow", .leftElbow), ("rightElbow", .rightElbow),
            ("leftWrist", .leftWrist), ("rightWrist", .rightWrist),
            ("leftHip", .leftHip), ("rightHip", .rightHip),
            ("leftKnee", .leftKnee), ("rightKnee", .rightKnee),
            ("leftAnkle", .leftAnkle), ("rightAnkle", .rightAnkle)
        ]
        for (name, key) in names {
            if let point = points[key], point.confidence >= 0.3 {
                joints[name] = [Double(point.location.x) * width / scale, Double(point.location.y) * height / scale, Double(point.confidence)]
            }
        }
    }
    var joints3d: [String: [Double]] = [:]
    if #available(macOS 14.0, *), use3D {
        let request3d = VNDetectHumanBodyPose3DRequest()
        if let backend = try? performPose(handler, request3d), let observation = request3d.results?.first {
            if !backends.contains(backend) { backends.append(backend) }
            let names: [(String, VNHumanBodyPose3DObservation.JointName)] = [
                ("leftShoulder", .leftShoulder), ("rightShoulder", .rightShoulder),
                ("leftElbow", .leftElbow), ("rightElbow", .rightElbow),
                ("leftWrist", .leftWrist), ("rightWrist", .rightWrist),
                ("leftHip", .leftHip), ("rightHip", .rightHip),
                ("leftKnee", .leftKnee), ("rightKnee", .rightKnee),
                ("leftAnkle", .leftAnkle), ("rightAnkle", .rightAnkle)
            ]
            for (name, key) in names {
                if let point = try? observation.recognizedPoint(key) {
                    let p = point.position.columns.3
                    if p.x.isFinite && p.y.isFinite && p.z.isFinite {
                        joints3d[name] = [Double(p.x), Double(p.y), Double(p.z)]
                    }
                }
            }
        }
    }
    try emitJSON(["time": time, "joints": joints, "joints3d": joints3d, "backend": backends.joined(separator: " + ")])
}
