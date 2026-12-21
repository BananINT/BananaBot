"""How the platform catalogue (platform/catalog.py) sees Instagram, and the
steps its onboarding page walks through."""
from __future__ import annotations

from bananabot.platform.accounts import AccountInfo, AccountSetup, SetupStep
from bananabot.platform.adapter import PlatformAdapter
from bananabot.platform.catalog import PlatformSpec
from bananabot.platform.instagram import PLATFORM


def _user_id(native: str) -> str:
    if not native.isascii() or not native.isdigit():
        raise ValueError("An Instagram user id is a number, such as instagram:17841400000000000.")
    return native


def _build() -> PlatformAdapter:
    from bananabot.platform.instagram.adapter import InstagramAdapter

    return InstagramAdapter()


async def _verify(token: str) -> AccountInfo:
    """Whose token this is, having checked it can read that account's messages."""
    from bananabot.platform.instagram.api import ApiError, InstagramApi

    api = InstagramApi(token)
    try:
        me = await api.me()
        await api.conversations()
    except ApiError as exc:
        if exc.rejected_token:
            raise ValueError("Instagram rejected this token. Generate a new one and paste all of it.") from exc
        if exc.forbidden:
            raise ValueError(
                f"The token works but cannot read messages: {exc} "
                "Check the messages permission and the “Allow access to messages” setting."
            ) from exc
        raise ValueError(str(exc)) from exc
    finally:
        await api.close()
    return AccountInfo(id=str(me.get("user_id") or me["id"]), name=str(me["username"]))


SETUP = AccountSetup(
    verify=_verify,
    secret_label="Access token",
    steps=(
        SetupStep(
            "Use a professional account",
            "In the Instagram app: Settings, Account type and tools, Switch to professional account. "
            "It is free, and the account must be public to be added in step 3.",
        ),
        SetupStep(
            "Let apps read its messages",
            "In the Instagram app: Settings, Messages and story replies, Message controls, Connected tools, "
            "then turn on Allow access to messages.",
        ),
        SetupStep(
            "Create a Meta app",
            "Choose the use case Other and the type Business, then add the Instagram product. "
            "You don't need App Review for accounts you manage yourself.",
            "https://developers.facebook.com/apps", "Open Meta for Developers",
        ),
        SetupStep(
            "Generate a token for each account",
            "In the app: Instagram, API setup with Instagram login, Generate access tokens. Add the account, "
            "log in, and copy the token. Meta shows it only once.",
        ),
    ),
    notes=(
        "Only one-to-one messages; group chats are not available to apps.",
        "The bot can only write to someone within 24 hours of their last message, so later reminders don't arrive.",
        "Replies are text only: no images, audio or files.",
    ),
)

SPEC = PlatformSpec(name=PLATFORM, label="Instagram", factory=_build, normalize_user_id=_user_id, accounts=SETUP)
