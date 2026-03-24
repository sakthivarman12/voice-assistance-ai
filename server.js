// ================================================================
// MediVoice — Backend Webhook Handler
// Node.js + Express
// Handles: Exotel/Twilio webhooks → STT → Claude → TTS → response
// ================================================================

import express from "express";
import Anthropic from "@anthropic-ai/sdk";
import { createClient } from "@supabase/supabase-js";
import Deepgram from "@deepgram/sdk";
import fetch from "node-fetch";
import "dotenv/config";

const app = express();
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SERVICE_KEY);
const deepgram = new Deepgram.Deepgram(process.env.DEEPGRAM_API_KEY);

// ── ACTIVE SESSIONS ──────────────────────────────────────────
// In production, use Redis instead of in-memory
const sessions = new Map();

// ================================================================
// INBOUND CALL WEBHOOK
// Exotel fires this when a patient calls the clinic number
// ================================================================
app.post("/webhook/inbound", async (req, res) => {
  const { CallSid, From, To } = req.body;

  // Find clinic by their phone number
  const { data: clinic } = await supabase
    .from("clinics")
    .select("*, faq_entries(*), doctors(*)")
    .eq("phone_number", To)
    .single();

  if (!clinic) {
    return res.send(buildTwiML("Sorry, this number is not configured. Goodbye."));
  }

  // Create call log entry
  const { data: callLog } = await supabase
    .from("call_logs")
    .insert({ clinic_id: clinic.id, call_sid: CallSid, direction: "inbound", caller_phone: From, status: "in-progress" })
    .select()
    .single();

  // Initialize conversation session
  sessions.set(CallSid, {
    clinicId: clinic.id,
    callLogId: callLog.id,
    callerPhone: From,
    clinic,
    messages: [],
    transcript: [],
  });

  // Greet the caller
  const greeting = `Thank you for calling ${clinic.name}. I'm your AI assistant. I can help you book appointments, answer questions about our services, or connect you with our team. How can I help you today?`;

  const audioUrl = await textToSpeech(greeting, clinic.tts_voice);

  res.send(buildGatherTwiML(audioUrl, CallSid));
});

// ================================================================
// GATHER (patient speaks → we process)
// ================================================================
app.post("/webhook/gather", async (req, res) => {
  const { CallSid, SpeechResult, Confidence } = req.body;

  const session = sessions.get(CallSid);
  if (!session) return res.send(buildTwiML("Session expired. Please call again."));

  const userSpeech = SpeechResult || "";
  session.transcript.push(`Patient: ${userSpeech}`);

  // Build LLM system prompt with clinic context
  const systemPrompt = buildSystemPrompt(session.clinic);

  // Add to conversation history
  session.messages.push({ role: "user", content: userSpeech });

  // Call Claude
  const response = await anthropic.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 300,
    system: systemPrompt,
    messages: session.messages,
  });

  const assistantReply = response.content[0].text;
  session.messages.push({ role: "assistant", content: assistantReply });
  session.transcript.push(`Assistant: ${assistantReply}`);

  // Check if intent was detected and handle side effects
  await handleIntent(session, userSpeech, assistantReply, req.body);

  // Convert reply to speech
  const audioUrl = await textToSpeech(assistantReply, session.clinic.tts_voice);

  // Check if call should end
  const shouldEnd = assistantReply.toLowerCase().includes("goodbye") ||
    assistantReply.toLowerCase().includes("have a good day") ||
    session.messages.length > 20;

  if (shouldEnd) {
    await finalizeCallLog(session, CallSid);
    return res.send(buildTwiML(null, audioUrl));
  }

  res.send(buildGatherTwiML(audioUrl, CallSid));
});

// ================================================================
// CALL STATUS WEBHOOK (fires when call ends)
// ================================================================
app.post("/webhook/status", async (req, res) => {
  const { CallSid, CallStatus, CallDuration } = req.body;
  const session = sessions.get(CallSid);

  if (session) {
    await finalizeCallLog(session, CallSid, {
      status: CallStatus === "completed" ? "completed" : "no-answer",
      duration: parseInt(CallDuration) || 0,
    });
    sessions.delete(CallSid);
  }

  res.sendStatus(200);
});

// ================================================================
// OUTBOUND CALL (n8n triggers this for reminders/follow-ups)
// ================================================================
app.post("/api/outbound/trigger", async (req, res) => {
  const { queueId } = req.body;

  const { data: item } = await supabase
    .from("outbound_queue")
    .select("*, patients(*), clinics(*)")
    .eq("id", queueId)
    .single();

  if (!item || item.status !== "pending") {
    return res.json({ success: false, reason: "Item not found or already processed" });
  }

  // Trigger Exotel outbound call
  // Replace with Twilio if needed: client.calls.create(...)
  const exotelResponse = await triggerExotelCall({
    from: item.clinics.phone_number,
    to: item.patients.phone,
    callbackUrl: `${process.env.BASE_URL}/webhook/outbound-answer?queueId=${queueId}`,
  });

  await supabase
    .from("outbound_queue")
    .update({ status: "sent", attempts: item.attempts + 1 })
    .eq("id", queueId);

  res.json({ success: true, callSid: exotelResponse.sid });
});

// ================================================================
// HELPER FUNCTIONS
// ================================================================

function buildSystemPrompt(clinic) {
  const faqText = clinic.faq_entries
    .map((f) => `Q: ${f.question}\nA: ${f.answer}`)
    .join("\n\n");

  const doctorList = clinic.doctors
    .map((d) => `${d.name} (${d.specialty})`)
    .join(", ");

  return `You are a voice assistant for ${clinic.name}, a medical clinic in India. 
You are speaking on the phone — keep responses SHORT (2-3 sentences max), natural, and conversational.
Do not use markdown, bullet points, or formatting. Speak like a friendly, professional receptionist.

CLINIC INFORMATION:
- Name: ${clinic.name}
- Doctors: ${doctorList}

FREQUENTLY ASKED QUESTIONS:
${faqText}

YOUR CAPABILITIES:
1. Book or cancel appointments — collect: doctor name, preferred date and time, patient name and phone number
2. Answer FAQ questions using the information above only — do not guess or make up information
3. Set up prescription reminders — ask for medication name and timing
4. Handle follow-up queries after appointments

IMPORTANT RULES:
- Never give medical advice or diagnose conditions
- If asked about something not in your FAQ, say "I don't have that information but our staff can help you when you visit"
- For urgent medical emergencies, immediately say "Please call 108 or go to the nearest emergency room"
- When you've collected all needed appointment details, confirm them back and say you've noted them
- End calls warmly: "Is there anything else I can help you with?"
- When done: "Thank you for calling ${clinic.name}. Have a good day. Goodbye."

Current date and time: ${new Date().toLocaleString("en-IN", { timeZone: "Asia/Kolkata" })}`;
}

async function handleIntent(session, userSpeech, assistantReply, reqBody) {
  const lowerReply = assistantReply.toLowerCase();
  const lowerSpeech = userSpeech.toLowerCase();

  // Detect appointment booking completion
  if (
    lowerReply.includes("i've noted") ||
    lowerReply.includes("appointment is confirmed") ||
    lowerReply.includes("booked your appointment")
  ) {
    // Extract details from conversation (simplified — enhance with structured output)
    await supabase.from("call_logs").update({ intent: "Appointment Booking" }).eq("id", session.callLogId);
  }

  // Detect FAQ intent
  else if (lowerSpeech.includes("timing") || lowerSpeech.includes("fee") || lowerSpeech.includes("doctor")) {
    await supabase.from("call_logs").update({ intent: "FAQ - " + detectFaqCategory(lowerSpeech) }).eq("id", session.callLogId);
  }

  // Detect cancellation
  else if (lowerSpeech.includes("cancel")) {
    await supabase.from("call_logs").update({ intent: "Appointment Cancellation" }).eq("id", session.callLogId);
  }
}

function detectFaqCategory(speech) {
  if (speech.includes("timing") || speech.includes("open") || speech.includes("hours")) return "Timing";
  if (speech.includes("fee") || speech.includes("cost") || speech.includes("price")) return "Fees";
  if (speech.includes("doctor") || speech.includes("specialist")) return "Doctors";
  if (speech.includes("insurance")) return "Insurance";
  return "General";
}

async function finalizeCallLog(session, callSid, extra = {}) {
  const fullTranscript = session.transcript.join("\n");
  await supabase
    .from("call_logs")
    .update({
      transcript: fullTranscript,
      status: extra.status || "completed",
      duration_seconds: extra.duration || null,
      intent: extra.intent || null,
    })
    .eq("call_sid", callSid);
}

async function textToSpeech(text, voice = "rachel") {
  // ElevenLabs TTS → returns audio URL (upload to Supabase Storage or S3)
  const response = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${getVoiceId(voice)}/stream`, {
    method: "POST",
    headers: {
      "xi-api-key": process.env.ELEVENLABS_API_KEY,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      text,
      model_id: "eleven_multilingual_v2",
      voice_settings: { stability: 0.6, similarity_boost: 0.8 },
    }),
  });

  const audioBuffer = await response.buffer();

  // Upload to Supabase Storage
  const fileName = `tts/${Date.now()}.mp3`;
  await supabase.storage.from("audio").upload(fileName, audioBuffer, { contentType: "audio/mpeg" });
  const { data } = supabase.storage.from("audio").getPublicUrl(fileName);
  return data.publicUrl;
}

function getVoiceId(voiceName) {
  const voices = {
    rachel: "21m00Tcm4TlvDq8ikWAM",
    adam: "pNInz6obpgDQGcFmaJgB",
    elli: "MF3mGyEYCl7XYWbV9V6O",
  };
  return voices[voiceName] || voices.rachel;
}

// Exotel-compatible TwiML builder
function buildTwiML(text, audioUrl) {
  if (audioUrl) {
    return `<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Play>${audioUrl}</Play>
</Response>`;
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="alice" language="en-IN">${text}</Say>
</Response>`;
}

function buildGatherTwiML(audioUrl, callSid) {
  return `<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Gather input="speech" action="${process.env.BASE_URL}/webhook/gather" speechTimeout="3" language="en-IN">
    <Play>${audioUrl}</Play>
  </Gather>
  <Redirect>${process.env.BASE_URL}/webhook/gather</Redirect>
</Response>`;
}

async function triggerExotelCall({ from, to, callbackUrl }) {
  // Exotel outbound call API
  const response = await fetch(
    `https://api.exotel.com/v1/Accounts/${process.env.EXOTEL_SID}/Calls/connect.json`,
    {
      method: "POST",
      headers: {
        Authorization: "Basic " + Buffer.from(`${process.env.EXOTEL_SID}:${process.env.EXOTEL_TOKEN}`).toString("base64"),
        "Content-Type": "application/x-www-form-urlencoded",
      },
      body: new URLSearchParams({ From: from, To: to, CallerId: from, StatusCallback: callbackUrl }),
    }
  );
  return response.json();
}

app.listen(3001, () => console.log("🎙️  MediVoice backend running on :3001"));

export default app;
