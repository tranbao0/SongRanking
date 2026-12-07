# Demo registry access

This Cloudflare Worker gives visitors with a GitHub account self-service, read-only access to the private registry data repository (see the main README "Git-synced registry database" section).
Requiring a GitHub login keeps the private data repository protected from anonymous crawlers while letting visitors invite themselves.

When a visitor clicks "Sign in with GitHub", the Worker reads their GitHub username using an OAuth token with no repository scopes and sends a pull-only collaborator invite using a separate configured token (`GITHUB_INVITE_PAT`).

## One-time setup

1. Deploy the Worker once to obtain its `*.workers.dev` URL:

```bash
cd tools/demo-access
npm install
npx wrangler deploy
```

2. Register a GitHub OAuth App under GitHub -> Settings -> Developer settings -> OAuth Apps -> New OAuth App:

- Set Homepage URL to your SongRanking repository URL.
- Set Authorization callback URL to `https://<your-worker>.workers.dev/callback`.
- Save the app, copy the **Client ID**, and generate a **Client Secret**.

3. Create a fine-grained Personal Access Token under GitHub -> Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens:

- Under Repository access, select **Only select repositories** and choose your registry data repository.
- Under Repository permissions, grant **Administration: Read and write** so the token can invite pull-only collaborators.

4. Store the secrets, set `DATA_REPO_OWNER` and `DATA_REPO_NAME` in `wrangler.toml`, and deploy again:

```bash
npx wrangler secret put GITHUB_CLIENT_ID
npx wrangler secret put GITHUB_CLIENT_SECRET
npx wrangler secret put GITHUB_INVITE_PAT
npx wrangler deploy
```

Share the deployed Worker URL with anyone who needs read-only demo access to the registry data repository.

## Rotating credentials

Regenerate or revoke the OAuth Client Secret or `GITHUB_INVITE_PAT` at any time without affecting existing collaborators.
Run the matching `npx wrangler secret put` command with the new value to update the Worker.
