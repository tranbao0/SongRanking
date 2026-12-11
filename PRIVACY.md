# Privacy Policy

This policy takes effect on December 5, 2026.

SongRanking is a local desktop tool that builds music chart videos and uploads them to YouTube on your behalf.
This policy explains how SongRanking handles Google user data when you connect a YouTube account.

## Data SongRanking accesses

SongRanking uses Google OAuth 2.0 and requests only the `https://www.googleapis.com/auth/youtube` scope.
SongRanking uses this scope to upload videos and thumbnails, to read the titles and privacy status of your channel's videos and playlists, to create playlists, and to add your videos to playlists.
On your first sign-in, SongRanking exchanges an authorization code and your local OAuth client credentials with Google for an access token and a refresh token.
On later runs, SongRanking uses your local client credentials and refresh token to renew expired access tokens with Google.
Each YouTube upload request sends the current access token to the YouTube Data API v3.
SongRanking uploads the selected video file directly to the YouTube Data API v3 with your provided, default, or chart-generated metadata.
This metadata includes the title, description, chapter timestamps, song links, tags, category ID, privacy status, a not-made-for-kids declaration, and an optional scheduled publish time.
SongRanking reads the returned YouTube video ID and displays the video ID and watch URL.
When the video is public, SongRanking then adds the video to the playlist that you choose or that the chart sets, and creates that playlist when it does not exist. SongRanking does not add unlisted or private videos to playlists.

## Data storage and sharing

The YouTube OAuth and upload workflow runs directly on your computer and uses no backend server.
Separate chart registry commands can interact with an optional external Git repository and never receive your YouTube OAuth credentials.
SongRanking stores your OAuth token (`youtube_token.json`) and default client secret (`client_secret.json`) outside the repository in your local configuration folder (`~/.config/SongRanking/` by default, or the folder set in `SONGRANKING_CONFIG_DIR`), or reads an external client-secret file when you pass `--client-secret`.
On POSIX systems, SongRanking writes `youtube_token.json` with owner-only `0600` mode and tightens permissions on the configuration folder (`0700`) and credential or token files located inside that folder (`0600`).
On Windows, file access permissions follow the folder where you store each credential or token file.
SongRanking does not collect, sell, rent, or transfer your Google user data or YouTube credentials to the developer or to any third party outside Google and YouTube.
Video files and metadata pass directly from your computer to the YouTube Data API v3.

## Google API Services User Data Policy

SongRanking's use and transfer to any other app of information received from Google APIs adhere to the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including the Limited Use requirements.

## Revoking access and deleting data

You can revoke SongRanking's access to your Google account at any time on the [Google Account permissions page](https://myaccount.google.com/permissions).
You can delete all stored credentials on your device by removing `youtube_token.json` and `client_secret.json` from your configuration folder and removing any custom `--client-secret` file you supplied.

## Third-party policies

When you upload videos through SongRanking, YouTube and Google process your content under the [Google Privacy Policy](https://policies.google.com/privacy).

## Contact

For questions about this privacy policy, open an issue at [https://github.com/tranbao0/SongRanking/issues](https://github.com/tranbao0/SongRanking/issues).
