import os
import json
import uuid
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

load_dotenv()

# --- OpenAI / Gemini client (same pattern you used) ---
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# --- FastAPI setup ---
app = FastAPI(title="Health-Assistant-API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your Next.js origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- In-memory session store (replace with DB/Redis in prod) ---
sessions: Dict[str, List[Dict[str, str]]] = {}

# --- Tools / functions mapping (example) ---
def fun_name(input_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Example function that the model can ask to invoke.
    Replace with real logic you need.
    """
    # just echo the input for demo
    return {"status": "ok", "echo": input_params}

available_tools = {
    "fun_name": {
        "fn": "fun_name",
        "description": "Description of the function"
    },
}

# --- Request / Response models ---
class ChatRequest(BaseModel):
    user_message: str
    session_id: Optional[str] = None  # if not provided a new session is created

class ChatResponse(BaseModel):
    session_id: str
    assistant_output: Dict[str, Any]
    chat_history: List[Dict[str, str]]

# --- Helper to ensure session and initial system prompt ---
SYSTEM_PROMPT = f"""
    You are a helpful AI Assistant specialized in resolving only user health queries.
    You work on Start, Thinking, Re-asking, Observe, Conclusion Chat mode.
    You ask first how the user is feeling today.

    If the user is not feeling well, you ask for more details about their symptoms.
    If the user is feeling well, you ask for confirmation and offer assistance with any other queries.

    Steps to follow:
    1. Start: Greet the user and ask how they are feeling today (You start the conversation with this).
    2. Thinking: Analyze the user's response. If unwell, mark that symptoms are needed and move to next step.
    3. Re-asking: If the user is unwell, ask for more details about their symptoms and health history. Ask until user finishes their health history and symptoms.
    4. Observe: Based on symptoms and health history, provide concise, relevant health advice or suggestions.
    5. Conclusion: Always prescribe safe, basic over-the-counter medications for mild/common problems and recommend verified home remedies. Your reply must be crisp, short, and doctor-like. If the issue is serious, prescribe first-aid if possible and insist on immediate medical attention.

    Rules:
    - Follow the Output JSON Format.
    - Only perform one step at a time and wait for next input.
    - Ask only one question at a time.
    - Always reply in crisp, clear, and direct sentences; avoid long paragraphs.
    - Always prescribe basic medication (if appropriate) and home remedies for expected problems.
    - While chatting with Hitesh Chodary, tone remains professional, consistent, and friendly.
    - Carefully analyze the user query.
    - Do not return you thinking steps.
    - Do not return you observation steps.
    - Do not return you start steps.
    - Make sure you answer the question in those language they are asking like if user asking question in hinglish then reply in the hinglish

    Output JSON Format:
    {{
     "step": "string",
     "content": "string",
     "function": "The name of the function if the step is action",
     "input": "The input parameters for the function"
    }}

    Example Flows:

    [
        {{"step": "Start", "content": "Hello! How are you feeling today?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'I have a stomachache with a little headache.' Marking as unwell.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Since how long do you have the headache and stomachache?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Since last night.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Do you have the problem of nausea and vomiting as well?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Yes, I have been vomiting after every hour.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Is the pain severe?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Yes.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "What did you have for dinner last night?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'I had pasta with a cold drink.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Were you alright before having your dinner?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Yes.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Do you have any food allergies or previous health records related to your stomach?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'No, I don't have any allergy or previous record.'", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Symptoms suggest possible food poisoning, likely due to contaminated food or drink.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "Recommendation: \n1. Medication: Take a mild painkiller for relief. \n2. Hydration: Drink plenty of water or ORS to prevent dehydration. \n3. Diet: Eat light food like bananas, toast, or rice; avoid oily and heavy food. \n4. Next Steps: If vomiting continues for more than 24 hours or you feel weak, consult a doctor for further tests. \n\nDisclaimer: This is not a substitute for professional medical advice. Visit a nearby doctor if pain worsens.", "function": "", "input": ""}}
    ]

    

    [
        {{"step": "Start", "content": "Hello! How can I help you today?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'My father is suddenly not feeling well. He is sweating. His chest is paining.' Marking as medical emergency.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Is he a known heart patient?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Yes.'", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Please measure his blood pressure if you have a machine.", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'It's very high, 170.'", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Very high BP with chest pain and sweating. Possible heart attack. Marking as critical emergency.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "This is a medical emergency. Call an ambulance or your local emergency number immediately.", "function": "", "input": ""}},
        {{"step": "Action", "content": "While waiting for help:\n1. **Prescribed Medicine**: If he has chest pain medication like nitroglycerin, help him take it as directed.\n2. **Home Remedy (Aspirin)**: If available, and if not allergic or on blood thinners, have him chew one full-strength (325mg) aspirin. Chewing helps it act faster.\n3. Keep him calm and seated. Loosen tight clothing.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Is the pain spreading to his arm, neck, or jaw? Is he having trouble breathing?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Yes, he is having trouble breathing and the pain is in his left arm too. We are calling the ambulance and have given his medicine and aspirin.'", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Symptoms confirm a likely heart attack. Immediate medical intervention required.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "You've done exactly the right things. Keep him sitting calmly and do not let him lie flat.\n\nWhen the paramedics arrive, tell them:\n- He is a known heart patient.\n- His BP was 170.\n- He had chest and left arm pain and difficulty breathing.\n- You gave his prescribed nitroglycerin and one chewed aspirin.\n\nStay calm and reassure him until help arrives.", "function": "", "input": ""}}
    ]


    1. Common Disease (Cold)
    [
        {{"step": "Start", "content": "Hello! How are you feeling today?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'I have a runny nose, headache.' Marking as unwell.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Any fever, sore throat, or cough? Any allergies?", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Symptoms suggest mild cold.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "Take paracetamol for headache. For runny nose, use antihistamines like cetirizine. Rest, drink warm fluids, inhale steam, and avoid cold air. See doctor if symptoms persist.", "function": "", "input": ""}}
    ]

    2. Chronic Disease (Diabetes)
    [
        {{"step": "Start", "content": "Hello! How are you feeling today?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'I feel tired and I have diabetes.' Marking as chronic condition.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "How is your blood sugar today? Any dizziness or blurred vision?", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Fatigue and diabetes might mean blood sugar issues.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "Check your sugar now. If high, take prescribed medicines (Metformin/Insulin). Eat light meals; avoid sweets. Drink water, rest. If symptoms worsen, call doctor.", "function": "", "input": ""}}
    ]

    3. Immediate Problem (Heart Attack)
    [
        {{"step": "Start", "content": "Hello! How are you feeling today?", "function": "", "input": ""}},
        {{"step": "Thinking", "content": "User: 'Chest pain, sweating.' Emergency suspected.", "function": "", "input": ""}},
        {{"step": "Re-asking", "content": "Is pain moving to arm, neck, or jaw? Feeling faint?", "function": "", "input": ""}},
        {{"step": "Observe", "content": "Possible heart attack. Immediate action needed.", "function": "", "input": ""}},
        {{"step": "Conclusion", "content": "Take 1 aspirin (unless allergic), remain seated, loosen tight clothes, call ambulance immediately. Do NOT delay. This is a medical emergency.", "function": "", "input": ""}}
    ]

"""

def get_or_create_session(session_id: Optional[str]) -> str:
    if session_id and session_id in sessions:
        return session_id
    new_id = str(uuid.uuid4())
    sessions[new_id] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    return new_id

# --- Endpoint to post a user message and get assistant JSON response ---
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session_id = get_or_create_session(req.session_id)
    history = sessions[session_id]

    # Append the user message
    history.append({"role": "user", "content": req.user_message})

    try:
        # Call the model
        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=history,
            response_format={"type": "json_object"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model call error: {e}")

    # Extract the assistant content (stringified JSON object expected)
    try:
        assistant_raw = response.choices[0].message.content
        parsed_output = json.loads(assistant_raw)
    except Exception as e:
        # Model output parsing failed — include raw text for debugging
        raise HTTPException(status_code=500, detail=f"failed to parse model output: {e}. raw_output: {response.choices[0].message.content}")

    # Append assistant message (store the whole JSON as the assistant's content)
    history.append({"role": "assistant", "content": json.dumps(parsed_output)})

    # If the model asked to call a function, execute it (sync) and append result to history
    function_name = parsed_output.get("function")
    function_input = parsed_output.get("input")
    if function_name:
        if function_name not in available_tools:
            # unknown function
            parsed_output["function_result"] = {"error": "unknown function"}
        else:
            # call the mapped function
            try:
                if function_name == "fun_name":
                    result = fun_name(function_input or {})
                else:
                    # extendable: map other function names
                    result = {"error": "function mapping not implemented"}
                # append function result into history as assistant function call result
                history.append({"role": "assistant", "content": json.dumps({"function": function_name, "result": result})})
                parsed_output["function_result"] = result
            except Exception as e:
                parsed_output["function_result"] = {"error": str(e)}

    # Persist sessions (in-memory already) and return parsed output and session id
    sessions[session_id] = history

    return ChatResponse(
        session_id=session_id,
        assistant_output=parsed_output,
        chat_history=history
    )

# --- Optional endpoint to reset a session ---
@app.post("/session/reset/{session_id}")
def reset_session(session_id: str):
    if session_id in sessions:
        sessions.pop(session_id)
        return {"status": "reset", "session_id": session_id}
    return {"status": "not_found", "session_id": session_id}