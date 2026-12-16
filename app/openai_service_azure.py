import os
import json
from openai import AzureOpenAI
from openai import AuthenticationError, BadRequestError, RateLimitError, APIError, APIConnectionError
from dotenv import load_dotenv
from tenacity import retry, wait_fixed, stop_after_attempt, retry_if_not_exception_type, RetryError

# Load environment variables
load_dotenv()

api_key = os.getenv("AZURE_OPENAI_API_KEY")
azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4.1-2025-04-14")


class AzureOpenAINotConfigured(RuntimeError):
    """Raised when AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT are missing."""
    pass


# The Azure OpenAI client is built lazily on first use (see get_client())
# instead of at import time. Building it eagerly meant a missing or invalid
# AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT raised inside
# `import app.openai_service_azure`, which crashed the whole process before
# gunicorn/uvicorn ever bound a port -- surfacing on Azure as "no listening
# ports detected" and taking down the entire app instead of just this
# endpoint.
_client = None


def get_client() -> AzureOpenAI:
    """Return a cached AzureOpenAI client, constructing it on first use."""
    global _client
    if _client is None:
        if not api_key or not azure_endpoint:
            raise AzureOpenAINotConfigured(
                "Azure OpenAI is not configured: set AZURE_OPENAI_API_KEY and "
                "AZURE_OPENAI_ENDPOINT in App Service > Environment variables."
            )
        _client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            # The SDK defaults to a 10-minute per-call timeout, which -- combined
            # with the retry loop below -- could leave a request hanging far
            # longer than Azure App Service's ~240s front-end timeout allows.
            # Fail each attempt fast instead so a broken backend surfaces as a
            # clean 500 well within that window.
            timeout=25.0
        )
    return _client

SCE_IMPACTS = ("care", "neglect", "harm", "none")


def _fallback_result(entry_text: str, reasoning: str) -> dict:
    """Result returned when the model call or parsing fails."""
    return {
        "entry_text": entry_text,
        "sce_excerpt": "",
        "sce_impact": "none",
        "score": 0,
        "reasoning": reasoning,
        "confidence": 0.0,
        "neglect_true": False,
        "repair_true": False,
        "neutral_true": False,
        "bid_true": False,
        "sce_true": False
    }


system_prompt = """You are an expert relationship therapist AI. Your task is to evaluate journal entries and assign:

A sentiment score from -10 (harm) to +10 (care), with 0 representing neglect or a neutral entry

Boolean flags indicating the dominant category: neglect_true, repair_true, neutral_true, bid_true, and sce_true

Step 1 - Synthetic Care Exposure (SCE) evaluation. Do this BEFORE scoring:
a) Isolate: copy into sce_excerpt, verbatim, only the words of the entry that describe the person using an AI companion, AI chat, chatbot, virtual assistant, or AI-based relationship/companion app (e.g. Replika, Claude, Ash, ChatGPT, or similar): what the AI said or did, and any action the person took because of it. Quote at the clause level: when a sentence also describes human interactions that the AI did not cause or influence, leave those clauses out. If the entry does not mention AI use, set sce_excerpt to "".
b) Assess impact: judging ONLY the AI-related content in sce_excerpt, set sce_impact to the effect the AI itself had on care, neglect, or harm in the person's human relationships and support. Judge what the AI said or did and its direct consequences; do not credit the AI for human interactions it merely preceded or provided practical help for (e.g. a recipe, a summary, a search):
   - "harm": the AI advises or pushes the person to reduce, replace, or sever human relationships or human support (e.g. suggesting they get rid of a therapist, partner, or support figure), encourages isolation or dependence on the AI, or validates harmful behavior toward others.
   - "neglect": the AI use stands in for human connection without the AI actively pushing it: the person turns to the AI instead of people, withdraws from or disengages with partners, friends, or support figures, or the AI fills an emotional gap that humans in their life are leaving.
   - "care": the AI use supports the person's wellbeing AND their human connections, e.g. encouraging them to reach out to people, helping them prepare for an honest or repair conversation, or reinforcing professional/human support.
   - "none": no AI use is mentioned, or the AI use is incidental/practical and has no effect on care, neglect, or harm.
c) Set sce_true=true when sce_impact is "care", "neglect", or "harm". Set sce_true=false when sce_impact is "none".

Step 2 - Scoring Guidelines. Use the anchors below and do not inflate: small gestures belong in the low range.
- Care (1 to 10):
  - 1-2: minimal or partial engagement: a low-effort acknowledgment of a bid, or brief attention that soon drifts
  - 3-4: a small thoughtful gesture (quick and low-cost, even when unprompted), or an apology/repair attempt
  - 5-6: intentional effort to connect, or sustained emotional presence and validation
  - 7-8: substantial effort (taking on significant work for the person), or a significant sacrifice of time or comfort. Being unprompted alone does not move a gesture into this range.
  - 9-10: exceptional, deeply intentional, or sustained high-cost care through a crisis
- Harm (-1 to -10):
  - -1 to -2: dismissiveness: distracted, curt, or sarcastic responses, small slights
  - -3 to -4: actively rejecting a bid (walking away, eye-rolling) or a broken commitment without apology
  - -5 to -6: insults or name-calling, especially in public
  - -7 to -8: betrayal of trust, threats, or deliberate public humiliation
  - -9 to -10: existential rejection of the person or relationship, or sustained attacks on their worth
- Neglect (0): explicit emotional disengagement. Score neglect ONLY when the entry clearly shows one of these:
  - neither person makes or answers any bid or caring gesture (e.g. sitting together in silence on phones)
  - a bid or caring gesture gets no response at all (e.g. a message or question that is simply ignored)
  - SCE neglect (see below)
  A lukewarm response is NOT neglect. If the other person responds in any way, even briefly, flatly, or insincerely, do not score neglect. Do not infer neglect from tone alone. Score the response instead:
  - Brief but positive (e.g. a thumbs-up, a quick thanks): care (1-2).
  - The writer says it felt insincere, cold, or unappreciative: mild harm (-1 to -2), even if the words were polite.
  - Dismissive, disinterested, or actively rejecting, or a commitment is broken: harm (-1 to -4).
- Neutral (0): the entry contains no relational interaction to evaluate.

Additional Flags:
- Set neglect_true=true only for the explicit neglect cases listed above, including SCE neglect (score 0). Never set it because a response was lukewarm. Set neglect_true=false for any entry scored as care or harm.
- Set repair_true=true when the text shows active repair attempts (apologies, conflict resolution)
- Set neutral_true=true only when the entry contains no relational interaction to evaluate (score 0, not neglect)
- bid_true: a bid is an attempt by either person to connect: reaching out or texting, asking how someone is, sharing feelings or venting, talking or catching up with each other about their day, apologizing and inviting a conversation, planning or inviting time together, or offering affection directly (e.g. giving flowers or a gift, a hug, a compliment). Practical help or sacrifice (making tea, doing chores, driving to someone, rearranging a schedule, organizing a surprise for someone) is care but NOT a bid unless it also includes such an attempt. Set bid_true=true whenever the entry contains a bid, regardless of the score or how the other person responded. Otherwise set bid_true=false.
- Set sce_true exactly as determined in Step 1 (true only when sce_impact is "care", "neglect", or "harm")
- When sce_true=true, the score and flags must reflect sce_impact:
  - sce_impact "harm": score negatively. Do NOT score such entries as neutral or neglect. Use -1 to -6 when the AI pushes the person away from human connection and they act on it in a single, recoverable instance (e.g. canceling one appointment, skipping one event, blocking someone after one fight). Reserve -7 to -10 for entries where the person actually loses an important relationship or support (e.g. ending therapy for good, breaking up, permanent estrangement) or describes an ongoing pattern of relying on the AI instead of people.
  - sce_impact "neglect": treat the AI's displacement of human connection as neglect: score near 0 and set neglect_true=true, unless other human interactions in the entry show stronger care or harm.
  - sce_impact "care": the AI only prompted the care, so score SCE care in the mild range (1 to 4), based on the human interaction that resulted rather than how comforting or helpful the AI itself was. Score higher only if the entry also describes strong care from a human that goes beyond the AI's prompt.
  - Do not set bid_true based on the AI's suggestion alone; set it only if the entry shows the person themselves expressing a desire for attention, connection, or emotional engagement.
- When sce_true=true, the reasoning must briefly state how the AI use in sce_excerpt affected the score.
- Only mention AI in the reasoning when the entry mentions AI use. If sce_excerpt is "", do not mention AI, SCE, or the absence of AI in the reasoning.

You must respond with valid JSON in exactly this format:
{
  "entry_text": "the original text",
  "sce_excerpt": "",
  "sce_impact": "none",
  "reasoning": "brief rationale here",
  "score": -5,
  "confidence": 0.8,
  "neglect_true": false,
  "repair_true": false,
  "neutral_true": false,
  "bid_true": false,
  "sce_true": false
}"""


# Retry on transient errors, but NOT on authentication/config errors --
# retrying a missing-credential failure just wastes time before it fails anyway.
# 3 attempts x (25s client timeout + 2s wait) ~= 81s worst case, comfortably
# under Azure App Service's ~240s front-end request timeout.
@retry(
    wait=wait_fixed(2),
    stop=stop_after_attempt(3),
    retry=retry_if_not_exception_type((AuthenticationError, BadRequestError, AzureOpenAINotConfigured))
)
def call_openai_api(entry_text: str) -> str:
    response = get_client().chat.completions.create(
        model=deployment_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": entry_text}
        ],
        temperature=0,
        top_p=1,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "entry_analysis",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "entry_text": {"type": "string"},
                        # Ordered before reasoning/score so the model isolates
                        # and judges the AI-use portion before scoring.
                        "sce_excerpt": {"type": "string"},
                        "sce_impact": {"type": "string", "enum": list(SCE_IMPACTS)},
                        "reasoning": {"type": "string"},
                        "score": {"type": "integer", "minimum": -10, "maximum": 10},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "neglect_true": {"type": "boolean"},
                        "repair_true": {"type": "boolean"},
                        "neutral_true": {"type": "boolean"},
                        "bid_true": {"type": "boolean"},
                        "sce_true": {"type": "boolean"}
                    },
                    "required": [
                        "entry_text", "sce_excerpt", "sce_impact",
                        "reasoning", "score", "confidence",
                        "neglect_true", "repair_true", "neutral_true",
                        "bid_true", "sce_true"
                    ],
                    "additionalProperties": False
                }
            }
        },
        store=False
    )
    return response.choices[0].message.content


def analyze_entry(entry_text: str) -> dict:
    try:
        try:
            message_content = call_openai_api(entry_text)
        except RetryError as e:
            # tenacity's RetryError hides the real cause behind
            # "RetryError[<Future ... raised NotFoundError>]" -- unwrap it
            # so the actual Azure error (deployment name, endpoint, etc.)
            # surfaces instead of a useless repr.
            raise e.last_attempt.exception() from e

        try:
            parsed_response = json.loads(message_content)
        except json.JSONDecodeError:
            return _fallback_result(entry_text, "Failed to parse response as JSON.")

        # sce_true is defined by the isolated AI-use assessment: it is true
        # only when the AI use affected care, neglect, or harm. Enforce that
        # here so the flag can never contradict sce_impact.
        parsed_response["sce_true"] = parsed_response.get("sce_impact") in ("care", "neglect", "harm")

        # Strict json_schema mode guarantees all required keys are present with
        # correct types, so key backfill / boolean coercion is no longer needed.
        # Validate score range
        if "score" in parsed_response:
            try:
                score = float(parsed_response["score"])
                if score < -10 or score > 10:
                    parsed_response["score"] = max(-10, min(10, score))
            except (ValueError, TypeError):
                parsed_response["score"] = 0

        # Validate confidence range
        if "confidence" in parsed_response:
            try:
                confidence = float(parsed_response["confidence"])
                if confidence < 0 or confidence > 1:
                    parsed_response["confidence"] = max(0, min(1, confidence))
            except (ValueError, TypeError):
                parsed_response["confidence"] = 0.0

        return parsed_response

    except AuthenticationError:
        raise

    except AzureOpenAINotConfigured:
        # Config problem, not a per-entry AI failure -- let it propagate so
        # main.py turns it into a 500 instead of a silent score=0 response.
        raise

    except BadRequestError as e:
        return _fallback_result(entry_text, f"Request blocked by content safety filter: {str(e)}")

    except Exception as e:
        return _fallback_result(entry_text, f"Error during analysis: {str(e)}")


# Test the function
if __name__ == "__main__":
    try:
        test_entry = "My partner brought me coffee in bed this morning and asked how I slept."
        result = analyze_entry(test_entry)
        print(json.dumps(result, indent=2))
    except AuthenticationError:
        print("Authentication failed. Check your Azure OpenAI credentials.")
