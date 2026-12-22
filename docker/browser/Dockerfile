# Playwright's own image: Chromium and every library it needs, already
# matched to this version. Keep the version in step with the playwright
# client uv.lock resolves for the bot — a server of a different version
# refuses the connection.
FROM mcr.microsoft.com/playwright:v1.62.0-noble

# Its fonts already cover the renders: Liberation Sans stands in for the
# Arial they ask for, Noto Color Emoji for emoji.

WORKDIR /app
RUN npm init -y > /dev/null && npm install --omit=dev playwright@1.62.0 && chown -R pwuser:pwuser /app

# Root only long enough to set up the firewall; the browser runs as pwuser.
RUN apt-get update && apt-get install -y --no-install-recommends iptables gosu \
    && rm -rf /var/lib/apt/lists/*
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 3000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["npx", "playwright", "run-server", "--port", "3000", "--host", "0.0.0.0"]
