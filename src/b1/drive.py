"""Optional local Google Drive import using a user-authorized OAuth session."""
import argparse
import io
import os
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def authorize(client_secret, token_path):
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
    credentials = flow.run_local_server(port=0)
    token_path = Path(token_path)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(credentials.to_json())
    os.chmod(token_path, 0o600)


def download_pdf(file_id, token_path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    credentials = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    if not credentials.valid:
        raise ValueError("Phiên Drive hết hạn. Chạy lại lệnh đăng nhập Drive.")
    service = build("drive", "v3", credentials=credentials)
    metadata = service.files().get(fileId=file_id, fields="name,mimeType,size", supportsAllDrives=True).execute()
    if metadata["mimeType"] != "application/pdf":
        raise ValueError("Chọn một tệp PDF trên Drive.")
    if int(metadata.get("size", 0)) > 50 * 1024 * 1024:
        raise ValueError("PDF vượt giới hạn 50 MiB của demo.")
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, service.files().get_media(fileId=file_id, supportsAllDrives=True))
    done = False
    while not done:
        _, done = downloader.next_chunk()
        if buffer.tell() > 50 * 1024 * 1024:
            raise ValueError("PDF vượt giới hạn 50 MiB của demo.")
    return buffer.getvalue(), metadata["name"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-secret", required=True, type=Path)
    parser.add_argument("--token", type=Path, default=Path(".b1/drive_token.json"))
    args = parser.parse_args()
    authorize(args.client_secret, args.token)
    print("Đã đăng nhập Drive cho web demo trên máy này.")


if __name__ == "__main__":
    main()
