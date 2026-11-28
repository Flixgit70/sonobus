#include "SonobusPluginProcessor.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const juce::String& message)
{
    if (!condition)
        throw std::runtime_error(message.toStdString());
}

void setParameter(juce::AudioProcessorValueTreeState& state, const juce::String& id, float normalizedValue)
{
    auto* parameter = state.getParameter(id);
    require(parameter != nullptr, "Missing parameter: " + id);
    parameter->setValueNotifyingHost(normalizedValue);
}

void compareParameters(juce::AudioProcessor& expected, juce::AudioProcessor& actual)
{
    const auto& expectedParameters = expected.getParameters();
    const auto& actualParameters = actual.getParameters();
    require(expectedParameters.size() == actualParameters.size(), "VST parameter count changed during state restore");

    for (int i = 0; i < expectedParameters.size(); ++i)
    {
        const auto expectedValue = expectedParameters.getUnchecked(i)->getValue();
        const auto actualValue = actualParameters.getUnchecked(i)->getValue();
        if (std::abs(expectedValue - actualValue) > 0.0001f)
        {
            throw std::runtime_error("VST parameter '" + expectedParameters.getUnchecked(i)->getName(128).toStdString() +
                                     "' at index " + std::to_string(i) + " did not round-trip (" +
                                     std::to_string(expectedValue) + " -> " + std::to_string(actualValue) + ")");
        }
    }
}

void comparePatchbay(SonobusAudioProcessor& expected, SonobusAudioProcessor& actual)
{
    require(actual.getPatchbaySendRoute(2, 5), "Send crosspoint did not round-trip");
    require(!actual.getPatchbaySendRoute(2, 6), "Disconnected send crosspoint became active");
    require(std::abs(actual.getPatchbaySendInputGain(2) - 0.42f) < 0.0001f, "Send input gain did not round-trip");
    require(std::abs(actual.getPatchbaySendOutputGain(5) - 0.71f) < 0.0001f, "Send output gain did not round-trip");
    require(std::abs(actual.getPatchbaySendRouteGain(2, 5) - 0.83f) < 0.0001f, "Send crosspoint gain did not round-trip");

    require(actual.getPatchbayReceiveRoute(3, 4, 7), "Receive crosspoint did not round-trip");
    require(std::abs(actual.getPatchbayReceiveInputGain(3, 4) - 0.55f) < 0.0001f, "Receive input gain did not round-trip");
    require(std::abs(actual.getPatchbayReceiveOutputGain(7) - 0.66f) < 0.0001f, "Receive output gain did not round-trip");
    require(std::abs(actual.getPatchbayReceiveRouteGain(3, 4, 7) - 0.77f) < 0.0001f, "Receive crosspoint gain did not round-trip");

    require(actual.getPatchbayInputLabel(2) == "Vocal Mic", "Input label did not round-trip");
    require(actual.getPatchbayOutputLabel(7) == "Control Room L", "Output label did not round-trip");
    require(actual.getPatchbayShowUserLabels() == expected.getPatchbayShowUserLabels(), "Patchbay label mode did not round-trip");
}

void setPatchbayValues(SonobusAudioProcessor& processor)
{
    processor.setPatchbaySendRoute(2, 5, true);
    processor.setPatchbaySendInputGain(2, 0.42f);
    processor.setPatchbaySendOutputGain(5, 0.71f);
    processor.setPatchbaySendRouteGain(2, 5, 0.83f);

    processor.setPatchbayReceiveRoute(3, 4, 7, true);
    processor.setPatchbayReceiveInputGain(3, 4, 0.55f);
    processor.setPatchbayReceiveOutputGain(7, 0.66f);
    processor.setPatchbayReceiveRouteGain(3, 4, 7, 0.77f);

    processor.setPatchbayInputLabel(2, "Vocal Mic");
    processor.setPatchbayOutputLabel(7, "Control Room L");
    processor.setPatchbayShowUserLabels(false);
}

bool expectedSendRoute(int input, int stream)
{
    return (input * 3 + stream * 5) % 7 < 2;
}

bool expectedReceiveRoute(int peer, int stream, int output)
{
    return (peer * 13 + stream * 3 + output * 5) % 23 == 0;
}

void setDensePatchbayMatrix(SonobusAudioProcessor& processor)
{
    processor.clearPatchbayRoutes();
    for (int input = 0; input < MAX_CHANNELS; ++input)
        for (int stream = 0; stream < MAX_CHANNELS; ++stream)
            if (expectedSendRoute(input, stream))
                processor.setPatchbaySendRoute(input, stream, true);

    for (int peer = 0; peer < MAX_PEERS; ++peer)
        for (int stream = 0; stream < MAX_CHANNELS; ++stream)
            for (int output = 0; output < MAX_CHANNELS; ++output)
                if (expectedReceiveRoute(peer, stream, output))
                    processor.setPatchbayReceiveRoute(peer, stream, output, true);
}

void compareDensePatchbayMatrix(SonobusAudioProcessor& actual)
{
    for (int input = 0; input < MAX_CHANNELS; ++input)
        for (int stream = 0; stream < MAX_CHANNELS; ++stream)
            require(actual.getPatchbaySendRoute(input, stream) == expectedSendRoute(input, stream),
                    "Send crosspoint matrix did not fully survive a repeated save/load");

    for (int peer = 0; peer < MAX_PEERS; ++peer)
        for (int stream = 0; stream < MAX_CHANNELS; ++stream)
            for (int output = 0; output < MAX_CHANNELS; ++output)
                require(actual.getPatchbayReceiveRoute(peer, stream, output) == expectedReceiveRoute(peer, stream, output),
                        "Receive crosspoint matrix did not fully survive a repeated save/load");
}
}

struct SonobusStateTestAccess
{
    static void clearRecents(SonobusAudioProcessor& p) { p.mRecentConnectionInfos.clear(); }
    static const juce::AudioBuffer<float>& send(SonobusAudioProcessor& p) { return p.sendWorkBuffer; }
    static void receive(SonobusAudioProcessor& p, int peer, int stream, const juce::AudioBuffer<float>& src,
                        juce::AudioBuffer<float>& dst) { p.mixPatchbayReceiveChannel(peer, stream, src, dst, src.getNumSamples(), 1.0f); }
    static void groups(SonobusAudioProcessor& p, int channels, bool changed)
    {
        p.setInputGroupCount(channels);
        if (p.getInputGroupCount()!=channels) throw std::runtime_error("Public channel group setter truncated channel count");
        for (int i = 0; i < channels; ++i) {
            auto& g = p.mInputChannelGroups[i];
            g.params = SonoAudio::ChannelGroupParams();
            g.params.chanStartIndex = i;
            g.params.numChannels = 1;
            g.params.gain = changed ? 0.5f : 1.0f;
            g.params.soloed = changed;
            g.params.centerPanLaw = changed ? 0.75f : 0.596f;
            if (changed) {
                g.params.muted = true;
                g.params.invertPolarity = true;
                g.params.monitor = 0.4f;
                g.params.pan[0] = 0.3f;
                g.params.panStereo[0] = -0.7f;
                g.params.panStereo[1] = 0.8f;
                g.params.panDestStartIndex = 4;
                g.params.panDestChannels = 18;
                g.params.monDestStartIndex = 6;
                g.params.monDestChannels = 18;
                g.params.sendMainMix = false;
                g.params.inReverbSend = 0.1f;
                g.params.monReverbSend = 0.2f;
                g.params.monitorDelayParams.enabled = true;
                g.params.monitorDelayParams.delayTimeMs = 17.0f;
                g.params.eqParams.para1Q = 2.5f;
                g.params.eqParams.para2Q = 5.5f;
                g.params.eqParams.enabled = true;
                g.params.eqParams.lowShelfGain = 2.0f;
                g.params.eqParams.lowShelfFreq = 75.0f;
                g.params.eqParams.highShelfGain = -3.0f;
                g.params.eqParams.highShelfFreq = 9000.0f;
                g.params.eqParams.para1Gain = 1.0f;
                g.params.eqParams.para1Freq = 180.0f;
                g.params.eqParams.para2Gain = -2.0f;
                g.params.eqParams.para2Freq = 450.0f;
                int fxIndex=0;
                for (auto* fx : {&g.params.compressorParams, &g.params.expanderParams, &g.params.limiterParams}) {
                    fx->enabled = true;
                    fx->thresholdDb = -21.0f + fxIndex;
                    fx->ratio = 3.0f + fxIndex;
                    fx->attackMs = 7.0f + fxIndex;
                    fx->releaseMs = 220.0f + fxIndex;
                    fx->makeupGainDb = 1.5f + fxIndex;
                    fx->automakeupGain = false;
                    ++fxIndex;
                }
            }
            g.params.name = "Lane " + juce::String(i + 1);
            g.commitAllParams();
        }
        if (changed) {
            p.mMetChannelGroup.params = p.mInputChannelGroups[0].params;
            p.mFilePlaybackChannelGroup.params = p.mInputChannelGroups[0].params;
            p.soundboardChannelProcessor->setChannelGroupParams(p.mInputChannelGroups[0].params);
        }
    }
    static void seedPeerSettings(SonobusAudioProcessor& p)
    {
        auto cache=std::make_unique<SonobusAudioProcessor::PeerStateCache>();
        cache->name="Participant A";
        cache->netbuf=37.5f; cache->netbufauto=2; cache->sendFormat=7;
        cache->mainGain=0.45f; cache->orderPriority=3;
        cache->numChanGroups=64; cache->numMultiChanGroups=64; cache->modifiedChanGroups=true;
        for (int i=0;i<64;++i) {
            cache->channelGroupParams[i].gain=0.2f+i*0.01f;
            cache->channelGroupMultiParams[i].gain=0.4f+i*0.01f;
            cache->channelGroupMultiParams[i].chanStartIndex=i;
            cache->channelGroupMultiParams[i].soloed=true;
        }
        p.mPeerStateCacheMap[cache->name]=*cache;
    }
    static void comparePeerSettings(SonobusAudioProcessor& a, SonobusAudioProcessor& b)
    {
        if (a.mPeerStateCacheMap.size()!=b.mPeerStateCacheMap.size()) throw std::runtime_error("Participant audio settings lost");
        for (auto& entry : a.mPeerStateCacheMap) {
            auto other=b.mPeerStateCacheMap.find(entry.first);
            if (other==b.mPeerStateCacheMap.end() || !entry.second.getValueTree().isEquivalentTo(other->second.getValueTree()))
                throw std::runtime_error("Participant buffer/codec/gain or 64-channel layout lost");
        }
    }
    static void compareGroups(SonobusAudioProcessor& a, SonobusAudioProcessor& b)
    {
        if (!a.mMetChannelGroup.params.getValueTree().isEquivalentTo(b.mMetChannelGroup.params.getValueTree())
            || !a.mFilePlaybackChannelGroup.params.getValueTree().isEquivalentTo(b.mFilePlaybackChannelGroup.params.getValueTree())
            || !a.soundboardChannelProcessor->getChannelGroupParams().getValueTree().isEquivalentTo(b.soundboardChannelProcessor->getChannelGroupParams().getValueTree()))
            throw std::runtime_error("Extra channel group state lost");
        if (a.mInputChannelGroupCount != b.mInputChannelGroupCount) throw std::runtime_error("Input group count lost");
        for (int i = 0; i < a.mInputChannelGroupCount; ++i) {
            auto& x = a.mInputChannelGroups[i].params;
            auto& y = b.mInputChannelGroups[i].params;
            if (!x.getValueTree().isEquivalentTo(y.getValueTree()) || x.soloed != y.soloed || x.centerPanLaw != y.centerPanLaw
                || x.eqParams.para1Q != y.eqParams.para1Q || x.eqParams.para2Q != y.eqParams.para2Q)
                throw std::runtime_error("Input group state lost at " + std::to_string(i + 1));
        }
    }
};

namespace {
void compareCompletePatchbay(SonobusAudioProcessor& a, SonobusAudioProcessor& b)
{
    auto same = [](float x, float y) { return std::abs(x-y) < 0.0001f; };
    for (int i=0; i<MAX_CHANNELS; ++i) {
        require(same(a.getPatchbaySendInputGain(i), b.getPatchbaySendInputGain(i)), "Send input gain " + juce::String(i+1));
        require(same(a.getPatchbaySendOutputGain(i), b.getPatchbaySendOutputGain(i)), "Send output gain " + juce::String(i+1));
        require(same(a.getPatchbayReceiveOutputGain(i), b.getPatchbayReceiveOutputGain(i)), "Receive output gain " + juce::String(i+1));
        require(a.getPatchbayInputLabel(i)==b.getPatchbayInputLabel(i), "Input label " + juce::String(i+1));
        require(a.getPatchbayOutputLabel(i)==b.getPatchbayOutputLabel(i), "Output label " + juce::String(i+1));
        for (int j=0; j<MAX_CHANNELS; ++j) {
            require(a.getPatchbaySendRoute(i,j)==b.getPatchbaySendRoute(i,j), "Send route " + juce::String(i+1)+":"+juce::String(j+1));
            require(same(a.getPatchbaySendRouteGain(i,j),b.getPatchbaySendRouteGain(i,j)), "Send route gain");
            for (int peer=0; peer<MAX_PEERS; ++peer) {
                require(a.getPatchbayReceiveRoute(peer,i,j)==b.getPatchbayReceiveRoute(peer,i,j), "Receive route " + juce::String(peer)+":"+juce::String(i+1)+":"+juce::String(j+1));
                require(same(a.getPatchbayReceiveRouteGain(peer,i,j),b.getPatchbayReceiveRouteGain(peer,i,j)), "Receive route gain");
            }
        }
        for (int peer=0; peer<MAX_PEERS; ++peer)
            require(same(a.getPatchbayReceiveInputGain(peer,i),b.getPatchbayReceiveInputGain(peer,i)), "Receive input gain");
    }
    require(a.getPatchbayShowUserLabels()==b.getPatchbayShowUserLabels(), "Label mode");
    // Effective auto width depends on the current host bus setup; its saved mode is compared with APVTS.
    SonobusStateTestAccess::compareGroups(a,b);
    SonobusStateTestAccess::comparePeerSettings(a,b);
}

void testComprehensivePersistence()
{
    auto a = std::make_unique<SonobusAudioProcessor>();
    auto b = std::make_unique<SonobusAudioProcessor>();
    SonobusStateTestAccess::clearRecents(*a);
    SonobusStateTestAccess::clearRecents(*b);
    SonobusStateTestAccess::groups(*a,64,true);
    SonobusStateTestAccess::seedPeerSettings(*a);
    a->prepareToPlay(48000,64);
    b->prepareToPlay(48000,64);
    for (int pass=0; pass<5; ++pass) {
        // All APVTS parameters at both boundaries and three interior settings.
        for (auto* p : a->getParameters()) {
            auto* ranged = dynamic_cast<juce::RangedAudioParameter*>(p);
            float normalized = pass * 0.25f;

            if (ranged) normalized = ranged->convertTo0to1(ranged->convertFrom0to1(normalized));
            p->setValueNotifyingHost(normalized);
        }
        a->clearPatchbayRoutes();
        for (int i=0;i<MAX_CHANNELS;++i) {
            a->setPatchbayInputLabel(i,pass%2 ? "" : "Mic "+juce::String(i+1));
            a->setPatchbayOutputLabel(i,pass%2 ? "" : "Out "+juce::String(i+1));
            a->setPatchbaySendInputGain(i,0.2f+i*0.01f);
            a->setPatchbaySendOutputGain(i,0.3f+i*0.01f);
            a->setPatchbayReceiveOutputGain(i,0.4f+i*0.01f);
            for (int j=0;j<MAX_CHANNELS;++j) {
                // Complementary patterns exercise every cell both on and off.
                const bool on = pass==4 || (i+j+pass)%2==0;
                a->setPatchbaySendRoute(i,j,on);
                a->setPatchbaySendRouteGain(i,j,0.5f+((i+j+pass)%10)*0.1f);
                for (int peer=0;peer<MAX_PEERS;++peer) {
                    a->setPatchbayReceiveRoute(peer,i,j,pass==4 || (i+j+peer+pass)%2==0);
                    a->setPatchbayReceiveRouteGain(peer,i,j,0.5f+((i+j+peer+pass)%10)*0.1f);
                }
            }
            for (int peer=0;peer<MAX_PEERS;++peer) a->setPatchbayReceiveInputGain(peer,i,0.5f+((i+peer)%10)*0.1f);
        }
        a->setPatchbayShowUserLabels(pass%2==0);
        for (bool xml : {false,true}) {
            juce::MemoryBlock data;
            a->getStateInformationWithOptions(data,!xml,true,xml);
            b->setStateInformationWithOptions(data.getData(),static_cast<int>(data.getSize()),!xml,true,xml);
            compareParameters(*a,*b);
            compareCompletePatchbay(*a,*b);
            b->prepareToPlay(48000,64);
            compareParameters(*a,*b);
            SonobusStateTestAccess::compareGroups(*a,*b);
            b->releaseResources();
            // A loaded processor must produce the same current state on its next save.
            juce::MemoryBlock again;
            b->getStateInformationWithOptions(again,!xml,true,xml);
            a->setStateInformationWithOptions(again.getData(),static_cast<int>(again.getSize()),!xml,true,xml);
            compareParameters(*b,*a);
            compareCompletePatchbay(*b,*a);
        }
    }
    std::cout << "PASS: all 135168 crosspoints on/off, every crosspoint and channel gain, 128 labels, groups and all VST parameters at five values, binary/XML repeated loads.\n";
}

void testExtraSettings()
{
    auto a=std::make_unique<SonobusAudioProcessor>();
    auto b=std::make_unique<SonobusAudioProcessor>();
    juce::MemoryBlock initial;
    a->getStateInformation(initial);
    auto tree=juce::ValueTree::readFromData(initial.getData(),initial.getSize());
    auto extra=tree.getChildWithName("ExtraState");
    for (int i=0;i<extra.getNumProperties();++i) {
        auto key=extra.getPropertyName(i);
        auto value=extra.getProperty(key);
        if (value.isBool()) extra.setProperty(key,!static_cast<bool>(value),nullptr);
    }
    extra.setProperty("UseUdpPort",0,nullptr);
    extra.setProperty("DefaultRecordingOptions",3,nullptr);
    extra.setProperty("DefaultRecordingFormat",1,nullptr);
    extra.setProperty("DefaultRecordingBitsPerSample",24,nullptr);
    extra.setProperty("PeerDisplayMode",1,nullptr);
    extra.setProperty("lastChatWidth",321,nullptr);
    extra.setProperty("lastSoundboardWidth",432,nullptr);
    extra.setProperty("chatFontSizeOffset",2,nullptr);
    extra.setProperty("lastWindowWidth",1100,nullptr);
    extra.setProperty("lastWindowHeight",800,nullptr);
    extra.setProperty("autoDropRateThreshNew",0.075,nullptr);
    extra.setProperty("langOverrideCode","de",nullptr);
    extra.setProperty("lastUsername","State Test",nullptr);
    const auto testDirectory = juce::File::getSpecialLocation(juce::File::tempDirectory);
    extra.setProperty("LastBrowseDir",testDirectory.getFullPathName(),nullptr);
    extra.setProperty("DefaultRecordDir",testDirectory.getFullPathName(),nullptr);
    extra.setProperty("DefaultRecordDirURL",juce::URL(testDirectory).toString(false),nullptr);
    for (bool xml : {false,true}) {
        juce::MemoryBlock data;
        { juce::MemoryOutputStream out(data,false);
          if (xml) out.writeString(tree.toXmlString()); else tree.writeToStream(out); }
        b->setStateInformationWithOptions(data.getData(),static_cast<int>(data.getSize()),false,true,xml);
        juce::MemoryBlock actualData;
        b->getStateInformation(actualData);
        auto actual=juce::ValueTree::readFromData(actualData.getData(),actualData.getSize()).getChildWithName("ExtraState");
        for (int i=0;i<extra.getNumProperties();++i) {
            auto key=extra.getPropertyName(i);
            if (extra.getProperty(key).isDouble())
                require(std::abs(double(extra.getProperty(key))-double(actual.getProperty(key)))<0.00001,"Extra setting "+key.toString());
            else
                require(extra.getProperty(key).toString()==actual.getProperty(key).toString(),"Extra setting "+key.toString()+" expected "+extra.getProperty(key).toString()+" got "+actual.getProperty(key).toString());
        }
    }
    std::cout << "PASS: all "<<extra.getNumProperties()<<" extra settings through binary and XML state.\n";
}

void testEveryDiscreteValue()
{
    auto a=std::make_unique<SonobusAudioProcessor>();
    auto b=std::make_unique<SonobusAudioProcessor>();
    SonobusStateTestAccess::clearRecents(*a);
    SonobusStateTestAccess::clearRecents(*b);
    int cases=0;
    for (auto* parameter : a->getParameters()) {
        int steps=parameter->getNumSteps();
        if (steps<2 || steps>256) continue;
        for (int entry=0;entry<steps;++entry) {
            parameter->setValueNotifyingHost(float(entry)/(steps-1));
            for (bool xml : {false,true}) {
                juce::MemoryBlock state;
                a->getStateInformationWithOptions(state,false,true,xml);
                b->setStateInformationWithOptions(state.getData(),static_cast<int>(state.getSize()),false,true,xml);
                compareParameters(*a,*b);
            }
            ++cases;
        }
        parameter->setValueNotifyingHost(parameter->getDefaultValue());
    }
    std::cout << "PASS: " << cases << " discrete parameter values, including every stream width 0..64, binary and XML.\n";
}

void testAudioRouting()
{
    for (int channels : {18, 32, 64}) {
        auto p=std::make_unique<SonobusAudioProcessor>();
        auto layout=p->getBusesLayout();
        for (int i=0;i<layout.inputBuses.size();++i) layout.inputBuses.set(i,juce::AudioChannelSet::disabled());
        for (int i=0;i<layout.outputBuses.size();++i) layout.outputBuses.set(i,juce::AudioChannelSet::disabled());
        // 18 channels also covers a stereo main bus plus eight auxiliary buses.
        if (channels==18) {
            for (int i=0;i<9;++i) layout.inputBuses.set(i,juce::AudioChannelSet::stereo());
            for (int i=0;i<9;++i) layout.outputBuses.set(i,juce::AudioChannelSet::stereo());
        } else {
            layout.inputBuses.set(0,juce::AudioChannelSet::discreteChannels(channels));
            layout.outputBuses.set(0,juce::AudioChannelSet::discreteChannels(channels));
        }
        require(p->setBusesLayout(layout),"Test bus layout rejected");
        SonobusStateTestAccess::groups(*p,channels,false);
        setParameter(p->getValueTreeState(),SonobusAudioProcessor::paramPatchbaySendChannelCount,float(channels)/MAX_CHANNELS);
        p->prepareToPlay(48000,64);
        p->clearPatchbayRoutes();
        juce::AudioBuffer<float> audio(channels,64);
        juce::MidiBuffer midi;
        audio.clear();
        p->processBlock(audio,midi); // settle the input gain ramp before measuring
        // One input active, one output selected; verify the full result including silence elsewhere.
        for (int input=0;input<channels;++input) {
            for (int output=0;output<channels;++output) {
                p->setPatchbaySendRoute(input,output,true);
                audio.clear();
                for (int sample=0;sample<64;++sample) audio.setSample(input,sample,0.125f);
                p->processBlock(audio,midi);
                const auto& sent=SonobusStateTestAccess::send(*p);
                for (int ch=0;ch<channels;++ch)
                    require(std::abs(sent.getSample(ch,63)-(ch==output ? 0.125f : 0.0f))<0.0001f,
                            "Audio send failed input "+juce::String(input+1)+" -> stream "+juce::String(output+1)+" with "+juce::String(channels)+" channels");
                p->setPatchbaySendRoute(input,output,false);
            }
        }
        juce::AudioBuffer<float> received(channels,64), mixed(channels,64);
        for (int peer : {0, MAX_PEERS-1})
            for (int input=0;input<channels;++input)
                for (int output=0;output<channels;++output) {
                    p->setPatchbayReceiveRoute(peer,input,output,true);
                    received.clear(); mixed.clear();
                    for (int sample=0;sample<64;++sample) received.setSample(input,sample,0.125f);
                    SonobusStateTestAccess::receive(*p,peer,input,received,mixed);
                    for (int ch=0;ch<channels;++ch)
                        require(std::abs(mixed.getSample(ch,63)-(ch==output ? 0.125f : 0.0f))<0.0001f,"Audio receive crosspoint failed");
                    p->setPatchbayReceiveRoute(peer,input,output,false);
                }
        p->releaseResources();
        std::cout << "PASS: actual send processBlock and receive matrix audio at every "<<channels<<" x "<<channels<<" crosspoint.\n";
    }
}
}

struct StateDirtyListener : juce::AudioProcessorListener {
    int changes = 0;
    void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override {}
    void audioProcessorChanged(juce::AudioProcessor*, const ChangeDetails& details) override {
        if (details.nonParameterStateChanged) ++changes;
    }
};

void testDirtyNotifications()
{
    auto p = std::make_unique<SonobusAudioProcessor>();
    StateDirtyListener listener;
    p->addListener(&listener);
    auto check = [&](auto edit) {
        int before = listener.changes;
        edit();
        require(listener.changes > before, "Patchbay edit failed to mark host state dirty");
    };
    check([&]{p->setPatchbaySendRoute(17,17,true);});
    check([&]{p->setPatchbayReceiveRoute(0,17,17,true);});
    check([&]{p->setPatchbaySendInputGain(17,0.5f);});
    check([&]{p->setPatchbaySendOutputGain(17,0.5f);});
    check([&]{p->setPatchbaySendRouteGain(17,17,0.5f);});
    check([&]{p->setPatchbayReceiveInputGain(0,17,0.5f);});
    check([&]{p->setPatchbayReceiveOutputGain(17,0.5f);});
    check([&]{p->setPatchbayReceiveRouteGain(0,17,17,0.5f);});
    check([&]{p->setPatchbayInputLabel(17,"Mic");});
    check([&]{p->setPatchbayOutputLabel(17,"Speaker");});
    check([&]{p->setPatchbayShowUserLabels(false);});
    check([&]{p->clearPatchbayRoutes();});
    p->removeListener(&listener);
    std::cout << "PASS: all 12 matrix edit types notify host of changed state.\n";
}

int main()
{
    try
    {
        juce::ScopedJuceInitialiser_GUI juceInitialiser;
        testDirtyNotifications();
        testComprehensivePersistence();
        testExtraSettings();
        testEveryDiscreteValue();
        testAudioRouting();
        auto sourceStorage = std::make_unique<SonobusAudioProcessor>();
        auto& source = *sourceStorage;
        auto restoredStorage = std::make_unique<SonobusAudioProcessor>();
        auto& restored = *restoredStorage;

        auto& sourceState = source.getValueTreeState();
        auto& restoredState = restored.getValueTreeState();
        const auto& parameters = source.getParameters();
        require(!parameters.isEmpty(), "Processor exposed no VST parameters");

        for (int i = 0; i < parameters.size(); ++i)
        {
            const auto* parameter = parameters.getUnchecked(i);
            const float value = parameter->getName(128) == "Reconnect Last" ? 0.0f
                              : (i % 2 == 0 ? 0.0f : 1.0f);
            source.getParameters().getUnchecked(i)->setValueNotifyingHost(value);
        }

        // Exercise bool and choice parameters at their enabled/alternate values too.
        setParameter(sourceState, SonobusAudioProcessor::paramMetEnabled, 1.0f);
        setParameter(sourceState, SonobusAudioProcessor::paramMainMonitorSolo, 1.0f);
        setParameter(sourceState, SonobusAudioProcessor::paramSendChannels, 0.67f);
        setParameter(sourceState, SonobusAudioProcessor::paramPatchbaySendChannelCount, 0.5f);
        setPatchbayValues(source);

        juce::MemoryBlock hostState;
        source.getStateInformation(hostState);
        restored.setStateInformation(hostState.getData(), static_cast<int>(hostState.getSize()));
        compareParameters(source, restored);
        comparePatchbay(source, restored);

        // Preset files in this product use the XML state format.
        juce::MemoryBlock presetState;
        source.getStateInformationWithOptions(presetState, false, true, true);
        setPatchbayValues(restored);
        restored.setStateInformationWithOptions(presetState.getData(), static_cast<int>(presetState.getSize()), false, true, true);
        compareParameters(source, restored);
        comparePatchbay(source, restored);

        // Saving again after a host restore must replace the embedded patchbay
        // snapshot instead of leaving the older PatchbayState node in place.
        setDensePatchbayMatrix(restored);
        auto hostRoundTripStorage = std::make_unique<SonobusAudioProcessor>();
        auto& hostRoundTrip = *hostRoundTripStorage;
        juce::MemoryBlock repeatedHostState;
        restored.getStateInformation(repeatedHostState);
        hostRoundTrip.setStateInformation(repeatedHostState.getData(), static_cast<int>(repeatedHostState.getSize()));
        compareDensePatchbayMatrix(hostRoundTrip);

        // Exercise the same repeated-save path through the XML preset format.
        auto presetRoundTripStorage = std::make_unique<SonobusAudioProcessor>();
        auto& presetRoundTrip = *presetRoundTripStorage;
        juce::MemoryBlock repeatedPresetState;
        restored.getStateInformationWithOptions(repeatedPresetState, false, true, true);
        presetRoundTrip.setStateInformationWithOptions(repeatedPresetState.getData(),
                                                        static_cast<int>(repeatedPresetState.getSize()), false, true, true);
        compareDensePatchbayMatrix(presetRoundTrip);

        std::cout << "PASS: all " << parameters.size()
                  << " VST parameters and complete send/receive patchbay matrices round-trip through host and XML preset state.\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
