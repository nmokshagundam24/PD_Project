from fastapi import APIRouter, Depends, Form, HTTPException
from sqlalchemy.orm import Session
import secrets

from config import resolve_site
from database import get_db
from models import Participant, Recording
from services.audio_storage import delete_participant_audio
from services.csv_storage import remove_master_csv_participant

router = APIRouter()

INVALID_CODE_MSG = "Invalid hospital code. Please check the code and try again."

# Participant codes: 6 uppercase characters, leaving out look-alikes (0/O, 1/I/L)
# so patients can read them out to a doctor without mistakes.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 6


def _new_participant_code(db: Session) -> str:
    """Return a random 6-character code not already used by another participant."""
    for _ in range(20):
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
        if not db.query(Participant).filter(Participant.participant_id == code).first():
            return code
    raise HTTPException(status_code=500, detail="Could not generate a participant code. Please try again.")


@router.post("/verify-code")
def verify_code(code: str = Form(...)):
    """Check a hospital access code before the participant starts."""
    if not resolve_site(code):
        raise HTTPException(status_code=401, detail=INVALID_CODE_MSG)
    return {"status": "ok"}


@router.post("/start-session")
def start_session(code: str = Form(...), db: Session = Depends(get_db)):
    """Generate a new anonymous participant for the hospital that owns this code."""
    site = resolve_site(code)
    if not site:
        raise HTTPException(status_code=401, detail=INVALID_CODE_MSG)

    participant_id = _new_participant_code(db)

    participant = Participant(participant_id=participant_id, site=site)
    db.add(participant)
    db.commit()

    return {
        "participant_id": participant_id,
        "status": "session_started",
    }


@router.post("/reset-session")
def reset_session(
    participant_id: str = Form(...),
    db: Session = Depends(get_db)
):
    """
    Discards all audio files and database records for this participant session
    (used when user retakes the entire assessment).
    """
    participant = db.query(Participant).filter(Participant.participant_id == participant_id).first()
    site = participant.site if participant else None

    # 1. Delete all audio files from server filesystem
    delete_participant_audio(participant_id, site)

    # 2. Delete all recordings from database
    db.query(Recording).filter(Recording.participant_id == participant_id).delete()

    # 3. Delete participant record
    if participant:
        db.delete(participant)

    db.commit()

    # 4. Remove participant from master CSV
    remove_master_csv_participant(participant_id, site)

    return {
        "status": "session_reset",
        "participant_id": participant_id,
    }
