"""Only what coindcx_client.py needs. No keys: this bot reads public prices and cannot place orders."""
from types import SimpleNamespace

settings = SimpleNamespace(api_base="https://api.coindcx.com", public_base="https://public.coindcx.com",
                           usdt_inr_override=0.0, api_key="", api_secret="")
