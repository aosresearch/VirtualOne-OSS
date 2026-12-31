// HostVideo on FFmpeg: NVDEC through the *_cuvid decoders when the host has it, software otherwise.
// Decoding is synchronous inside Decode(), which IrisCodec calls from its own worker thread.

#include "HostVideo.hpp"

#ifdef DM2Q_HAVE_FFMPEG

#include "HostChoices.hpp"
#include "Log.hpp"
#include "VideoBitstream.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

static constexpr Types::U32 MAX_LOGGED_ERRORS = 8u;
static constexpr size_t MAX_PARAMETER_SETS = 64u;
// NVDEC answers within a few packets; past this many without a frame it is not going to.
static constexpr size_t MAX_HARDWARE_TRIAL_PACKETS = 32u;
static constexpr int SOFTWARE_THREADS = 4;

struct ParameterSet
{
    Types::U32 type;
    std::vector<Types::U8> data;
};

struct HostVideo::Decoder
{
    HostVideo::Codec codec;
    AVCodecContext* context;
    AVPacket* packet;
    AVFrame* picture;
    SwsContext* scaler;
    int scalerWidth;
    int scalerHeight;
    int scalerFormat;
    bool scalerFullRange;
    bool hardware;
    bool hardwareProven;           // NVDEC has produced a frame for this stream
    std::vector<AVPacket*> trial;  // packets to replay in software while it has not
    std::vector<ParameterSet> parameterSets;
    bool sendParameterSets;        // the decoder may not have them: new, flushed, or sent on their own
    bool undrained;
    std::deque<HostVideo::Frame> frames;
    Types::U32 errors;
};

static std::atomic<bool> hardwareMissing[3];

static AVCodecID CodecId(HostVideo::Codec codec)
{
    if (codec == HostVideo::Codec::Hevc) return AV_CODEC_ID_HEVC;
    if (codec == HostVideo::Codec::Vp9) return AV_CODEC_ID_VP9;

    return AV_CODEC_ID_H264;
}

static const char* HardwareName(HostVideo::Codec codec)
{
    if (codec == HostVideo::Codec::Hevc) return "hevc_cuvid";
    if (codec == HostVideo::Codec::Vp9) return "vp9_cuvid";

    return "h264_cuvid";
}

static void Warn(HostVideo::Decoder& decoder, const char* what, int error)
{
    char text[AV_ERROR_MAX_STRING_SIZE] = {};

    if (decoder.errors++ >= MAX_LOGGED_ERRORS) return;

    av_strerror(error, text, sizeof(text));
    LOG_WARN(Log::Category::Device, "hostvideo: %s: %s", what, text);
}

// Pick a system-memory format, so that NVDEC frames are downloaded for us.
static AVPixelFormat SystemMemoryFormat(AVCodecContext*, const AVPixelFormat* formats)
{
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
    {
        const AVPixFmtDescriptor* description = av_pix_fmt_desc_get(*formats);

        if (description && (description->flags & AV_PIX_FMT_FLAG_HWACCEL) == 0) return *formats;
    }

    return AV_PIX_FMT_NONE;
}

static bool Open(HostVideo::Decoder& decoder, const AVCodec* codec, bool hardware)
{
    if (!codec) return false;

    AVCodecContext* context = avcodec_alloc_context3(codec);

    if (!context) return false;

    context->get_format = SystemMemoryFormat;

    if (hardware)
    {
        // For cuvid this only removes the extra display delay; frames still come out in display order.
        context->flags |= AV_CODEC_FLAG_LOW_DELAY;
    }
    else
    {
        // Frame threading would hold back one frame per thread.
        context->thread_type = FF_THREAD_SLICE;
        context->thread_count = SOFTWARE_THREADS;
    }

    if (avcodec_open2(context, codec, nullptr) < 0)
    {
        avcodec_free_context(&context);
        return false;
    }

    avcodec_free_context(&decoder.context);
    decoder.context = context;
    decoder.hardware = hardware;
    decoder.hardwareProven = false;
    decoder.sendParameterSets = true;
    decoder.undrained = false;
    LOG_INFO(Log::Category::Device, "hostvideo: decoding with %s", codec->name);

    return true;
}

static bool OpenSoftware(HostVideo::Decoder& decoder)
{
    return Open(decoder, avcodec_find_decoder(CodecId(decoder.codec)), false);
}

static void ClearTrial(HostVideo::Decoder& decoder)
{
    for (AVPacket* packet : decoder.trial) av_packet_free(&packet);

    decoder.trial.clear();
}

static bool Scale(HostVideo::Decoder& decoder, const AVFrame& picture, HostVideo::Frame& frame)
{
    const bool fullRange = picture.color_range == AVCOL_RANGE_JPEG;

    if (!decoder.scaler || decoder.scalerWidth != picture.width || decoder.scalerHeight != picture.height ||
        decoder.scalerFormat != picture.format || decoder.scalerFullRange != fullRange)
    {
        sws_freeContext(decoder.scaler);
        decoder.scaler = sws_alloc_context();
        if (!decoder.scaler) return false;

        av_opt_set_int(decoder.scaler, "srcw", picture.width, 0);
        av_opt_set_int(decoder.scaler, "srch", picture.height, 0);
        av_opt_set_int(decoder.scaler, "src_format", picture.format, 0);
        av_opt_set_int(decoder.scaler, "src_range", fullRange ? 1 : 0, 0);
        av_opt_set_int(decoder.scaler, "dstw", picture.width, 0);
        av_opt_set_int(decoder.scaler, "dsth", picture.height, 0);
        av_opt_set_int(decoder.scaler, "dst_format", AV_PIX_FMT_NV12, 0);
        av_opt_set_int(decoder.scaler, "dst_range", 0, 0);
        av_opt_set_int(decoder.scaler, "sws_flags", SWS_BILINEAR, 0);

        if (sws_init_context(decoder.scaler, nullptr, nullptr) < 0)
        {
            sws_freeContext(decoder.scaler);
            decoder.scaler = nullptr;
            return false;
        }

        decoder.scalerWidth = picture.width;
        decoder.scalerHeight = picture.height;
        decoder.scalerFormat = picture.format;
        decoder.scalerFullRange = fullRange;
    }

    Types::U8* planes[4] = { frame.luma.data(), frame.chroma.data(), nullptr, nullptr };
    const int strides[4] = { static_cast<int>(frame.lumaStride), static_cast<int>(frame.chromaStride), 0, 0 };

    return sws_scale(decoder.scaler, picture.data, picture.linesize, 0, picture.height, planes, strides) == picture.height;
}

// Frames are 8-bit video-range NV12, which is what the VideoToolbox backend asks for.
static bool Convert(HostVideo::Decoder& decoder, const AVFrame& picture, HostVideo::Frame& frame)
{
    const Types::U32 width = static_cast<Types::U32>(picture.width);
    const Types::U32 height = static_cast<Types::U32>(picture.height);
    const Types::U32 chromaRows = (height + 1u) / 2u;

    frame.width = width;
    frame.height = height;
    frame.timestamp = static_cast<Types::U64>(picture.pts);
    frame.lumaStride = (width + 1u) & ~1u;
    frame.chromaStride = frame.lumaStride;
    frame.luma.resize(static_cast<size_t>(frame.lumaStride) * height);
    frame.chroma.resize(static_cast<size_t>(frame.chromaStride) * chromaRows);

    const bool videoRange = picture.color_range != AVCOL_RANGE_JPEG;

    if (!videoRange || (picture.format != AV_PIX_FMT_NV12 && picture.format != AV_PIX_FMT_YUV420P)) return Scale(decoder, picture, frame);

    av_image_copy_plane(frame.luma.data(), static_cast<int>(frame.lumaStride), picture.data[0], picture.linesize[0], picture.width, picture.height);

    if (picture.format == AV_PIX_FMT_NV12)
    {
        av_image_copy_plane(frame.chroma.data(), static_cast<int>(frame.chromaStride), picture.data[1], picture.linesize[1],
                            static_cast<int>(frame.chromaStride), static_cast<int>(chromaRows));
        return true;
    }

    const Types::U32 pairs = frame.chromaStride / 2u;

    for (Types::U32 row = 0; row < chromaRows; ++row)
    {
        const Types::U8* blue = picture.data[1] + static_cast<ptrdiff_t>(row) * picture.linesize[1];
        const Types::U8* red = picture.data[2] + static_cast<ptrdiff_t>(row) * picture.linesize[2];
        Types::U8* target = frame.chroma.data() + static_cast<size_t>(row) * frame.chromaStride;

        for (Types::U32 column = 0; column < pairs; ++column)
        {
            target[column * 2u] = blue[column];
            target[column * 2u + 1u] = red[column];
        }
    }

    return true;
}

// Moves finished pictures into decoder.frames. Returns AVERROR(EAGAIN), AVERROR_EOF or a decode error.
static int Collect(HostVideo::Decoder& decoder)
{
    while (true)
    {
        const int status = avcodec_receive_frame(decoder.context, decoder.picture);

        if (status < 0) return status;

        HostVideo::Frame frame;

        if (Convert(decoder, *decoder.picture, frame)) decoder.frames.push_back(std::move(frame));
        else Warn(decoder, "a frame could not be converted to NV12", AVERROR(EINVAL));

        av_frame_unref(decoder.picture);
        decoder.hardwareProven = decoder.hardware;
        ClearTrial(decoder);
    }
}

static int Submit(HostVideo::Decoder& decoder, const AVPacket* packet)
{
    int status = avcodec_send_packet(decoder.context, packet);

    if (status == AVERROR(EAGAIN))
    {
        status = Collect(decoder);
        if (status == AVERROR(EAGAIN)) status = avcodec_send_packet(decoder.context, packet);
    }

    if (status < 0) return status;

    decoder.undrained = true;
    status = Collect(decoder);

    return status == AVERROR(EAGAIN) ? 0 : status;
}

// NVDEC can open and still refuse the stream (profile, size, no free session): start over in software.
static int FallBack(HostVideo::Decoder& decoder, int error)
{
    std::vector<AVPacket*> packets = std::move(decoder.trial);

    decoder.trial.clear();
    Warn(decoder, "NVDEC refused the stream, switching to software", error);

    int status = OpenSoftware(decoder) ? 0 : AVERROR_DECODER_NOT_FOUND;

    for (AVPacket* packet : packets)
    {
        if (decoder.hardware) break;
        status = Submit(decoder, packet);
    }

    // The first replayed packet carried the parameter sets.
    if (!packets.empty()) decoder.sendParameterSets = false;
    for (AVPacket* packet : packets) av_packet_free(&packet);

    return status;
}

// Returns true when the packet holds picture data.
static bool ScanNals(HostVideo::Decoder& decoder, const Types::U8* annexB, Types::U64 bytes)
{
    const bool hevc = decoder.codec == HostVideo::Codec::Hevc;
    std::vector<VideoBitstream::Nal> nals;
    bool slices = false;

    VideoBitstream::SplitAnnexB(annexB, bytes, hevc, nals);

    for (const VideoBitstream::Nal& nal : nals)
    {
        const bool parameters = hevc ? nal.type >= VideoBitstream::HEVC_NAL_VPS && nal.type <= VideoBitstream::HEVC_NAL_PPS
                                     : nal.type == VideoBitstream::AVC_NAL_SPS || nal.type == VideoBitstream::AVC_NAL_PPS;

        if (!parameters)
        {
            slices |= hevc ? nal.type < VideoBitstream::HEVC_NAL_VPS : nal.type >= 1u && nal.type <= VideoBitstream::AVC_NAL_IDR;
            continue;
        }

        auto& sets = decoder.parameterSets;

        // Newest last, so that it wins when the sets are sent again.
        std::erase_if(sets, [&nal](const ParameterSet& set) {
            return set.data.size() == nal.bytes && std::memcmp(set.data.data(), nal.data, nal.bytes) == 0;
        });
        if (sets.size() >= MAX_PARAMETER_SETS) sets.erase(sets.begin());
        sets.push_back({ nal.type, std::vector<Types::U8>(nal.data, nal.data + nal.bytes) });
    }

    return slices;
}

static std::vector<Types::U8> ParameterSetPrefix(const HostVideo::Decoder& decoder)
{
    static constexpr Types::U8 START_CODE[4] = { 0, 0, 0, 1 };
    std::vector<ParameterSet> sets = decoder.parameterSets;
    std::vector<Types::U8> prefix;

    // NAL types ascend in dependency order for both codecs: (VPS,) SPS, PPS.
    std::stable_sort(sets.begin(), sets.end(), [](const ParameterSet& a, const ParameterSet& b) { return a.type < b.type; });

    for (const ParameterSet& set : sets)
    {
        prefix.insert(prefix.end(), START_CODE, START_CODE + 4);
        prefix.insert(prefix.end(), set.data.begin(), set.data.end());
    }

    return prefix;
}

bool HostVideo::Available()
{
    return avcodec_find_decoder(AV_CODEC_ID_H264) != nullptr;
}

HostVideo::Decoder* HostVideo::Create(HostVideo::Codec codec)
{
    auto* decoder = new HostVideo::Decoder();
    std::atomic<bool>& missing = hardwareMissing[static_cast<size_t>(codec)];

    decoder->codec = codec;
    decoder->packet = av_packet_alloc();
    decoder->picture = av_frame_alloc();

    bool opened = false;

    // Without the device there is nothing to try, and libcuda may be installed all the same.
    if (!missing.load() && HostChoices::HasNvidiaDevice())
    {
        opened = Open(*decoder, avcodec_find_decoder_by_name(HardwareName(codec)), true);
        if (!opened) missing.store(true);
    }

    if (!opened) opened = OpenSoftware(*decoder);

    if (!opened || !decoder->packet || !decoder->picture)
    {
        LOG_WARN(Log::Category::Device, "hostvideo: FFmpeg has no usable %s decoder", avcodec_get_name(CodecId(codec)));
        HostVideo::Destroy(decoder);
        return nullptr;
    }

    return decoder;
}

void HostVideo::Destroy(HostVideo::Decoder* decoder)
{
    if (!decoder) return;

    ClearTrial(*decoder);
    sws_freeContext(decoder->scaler);
    av_frame_free(&decoder->picture);
    av_packet_free(&decoder->packet);
    avcodec_free_context(&decoder->context);
    delete decoder;
}

bool HostVideo::Decode(HostVideo::Decoder* decoder, const Types::U8* annexB, Types::U64 bytes, Types::U64 timestamp)
{
    if (!decoder) return false;
    if (bytes == 0) return true;

    std::vector<Types::U8> prefix;

    if (decoder->codec != HostVideo::Codec::Vp9)
    {
        if (!ScanNals(*decoder, annexB, bytes))
        {
            // FFmpeg reports parameter sets without a picture as an error, so they go out with the next one.
            decoder->sendParameterSets = true;
            return true;
        }

        if (decoder->sendParameterSets) prefix = ParameterSetPrefix(*decoder);
    }

    decoder->sendParameterSets = false;

    AVPacket* packet = decoder->packet;
    int status = prefix.size() + bytes > static_cast<Types::U64>(INT32_MAX - AV_INPUT_BUFFER_PADDING_SIZE)
                     ? AVERROR(EINVAL)
                     : av_new_packet(packet, static_cast<int>(prefix.size() + bytes));

    if (status >= 0)
    {
        if (!prefix.empty()) std::memcpy(packet->data, prefix.data(), prefix.size());
        std::memcpy(packet->data + prefix.size(), annexB, bytes);
        packet->pts = static_cast<int64_t>(timestamp);

        if (decoder->hardware && !decoder->hardwareProven)
        {
            if (AVPacket* copy = av_packet_clone(packet)) decoder->trial.push_back(copy);
        }

        status = Submit(*decoder, packet);
        av_packet_unref(packet);

        if (decoder->hardware && !decoder->hardwareProven && (status < 0 || decoder->trial.size() >= MAX_HARDWARE_TRIAL_PACKETS))
            status = FallBack(*decoder, status < 0 ? status : AVERROR(ETIMEDOUT));
    }

    if (status < 0) Warn(*decoder, "a frame could not be decoded", status);

    return status >= 0;
}

void HostVideo::Flush(HostVideo::Decoder* decoder)
{
    // IrisCodec repeats the flush until its drain completes.
    if (!decoder || !decoder->undrained) return;

    for (int attempt = 0; attempt < 2; ++attempt)
    {
        int status = avcodec_send_packet(decoder->context, nullptr);

        // A decode error does not end the drain; EOF does.
        for (Types::U32 errors = 0; status != AVERROR_EOF && status != AVERROR(EAGAIN) && errors < MAX_LOGGED_ERRORS; ++errors)
            status = Collect(*decoder);

        if (!decoder->hardware || decoder->hardwareProven || decoder->trial.empty()) break;

        FallBack(*decoder, status);
    }

    // Leave the drained state, so that the decoder accepts packets again.
    avcodec_flush_buffers(decoder->context);
    decoder->sendParameterSets = true;
    decoder->undrained = false;
}

bool HostVideo::TakeFrame(HostVideo::Decoder* decoder, HostVideo::Frame& frame)
{
    if (!decoder || decoder->frames.empty()) return false;

    frame = std::move(decoder->frames.front());
    decoder->frames.pop_front();

    return true;
}

Types::U32 HostVideo::PendingFrames(HostVideo::Decoder* decoder)
{
    return decoder ? static_cast<Types::U32>(decoder->frames.size()) : 0u;
}

#else

// Built without FFmpeg: IrisCodec treats a null decoder as "no frames".
bool HostVideo::Available() { return false; }
HostVideo::Decoder* HostVideo::Create(HostVideo::Codec) { return nullptr; }
void HostVideo::Destroy(HostVideo::Decoder*) {}
bool HostVideo::Decode(HostVideo::Decoder*, const Types::U8*, Types::U64, Types::U64) { return false; }
void HostVideo::Flush(HostVideo::Decoder*) {}
bool HostVideo::TakeFrame(HostVideo::Decoder*, HostVideo::Frame&) { return false; }
Types::U32 HostVideo::PendingFrames(HostVideo::Decoder*) { return 0u; }

#endif
