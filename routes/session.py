from fastapi import APIRouter, Depends, Form, HTTPException
from sqlalchemy.orm import Session
import uuid

from config import resolve_site
from database import get_db
from models import Participant, Recording
from services.audio_storage import delete_participant_audio
from services.csv_storage import remove_master_csv_participant

router = APIRouter()

INVALID_CODE_MSG = "Invalid hospital code. Please check the code and try again."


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

    participant_id = str(uuid.uuid4())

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
