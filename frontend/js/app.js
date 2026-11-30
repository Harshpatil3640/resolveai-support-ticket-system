
"use strict";

// =========================================
// RESOLVEAI - LOGIN FUNCTIONALITY
// =========================================

// Shared request, error and token helpers (common.js).
const {
    safeFetch,
    getApiErrorMessage,
    readJsonResponse,
    setAccessToken
} = window.ResolveAI;

// Select login form elements.
const loginForm = document.getElementById("loginForm");

const emailInput = document.getElementById("emailInput");
const passwordInput = document.getElementById("passwordInput");

const loginAlert = document.getElementById("loginAlert");
const loginButton = document.getElementById("loginButton");


// =========================================
// DISPLAY LOGIN MESSAGES
// =========================================

function showLoginMessage(message, type = "danger") {

    loginAlert.textContent = message;

    loginAlert.classList.remove(
        "d-none",
        "alert-danger",
        "alert-success"
    );

    loginAlert.classList.add(`alert-${type}`);
}


// =========================================
// HIDE LOGIN MESSAGES
// =========================================

function hideLoginMessage() {

    loginAlert.textContent = "";

    loginAlert.classList.add("d-none");

    loginAlert.classList.remove(
        "alert-danger",
        "alert-success"
    );

}


// =========================================
// RATE-LIMIT MESSAGES
// =========================================

// Retry-After is a whole number of seconds (the API never sends an
// HTTP date). Anything else yields null and a message without a delay.
function parseRetryAfterSeconds(value) {

    if (typeof value !== "string" || !/^\d{1,6}$/.test(value.trim())) {
        return null;
    }

    const seconds = Number(value.trim());

    return seconds > 0 ? seconds : null;
}


function describeWait(seconds) {

    if (seconds < 60) {
        return seconds === 1 ? "1 second" : `${seconds} seconds`;
    }

    const minutes = Math.ceil(seconds / 60);

    return minutes === 1 ? "1 minute" : `${minutes} minutes`;
}


function rateLimitMessage(response) {

    const seconds = parseRetryAfterSeconds(
        response.headers.get("Retry-After")
    );

    if (seconds === null) {
        return "Too many sign-in attempts. Please wait a few minutes " +
            "before trying again.";
    }

    return "Too many sign-in attempts. Please try again in " +
        `${describeWait(seconds)}.`;
}


// =========================================
// HANDLE LOGIN FORM SUBMISSION
// =========================================

loginForm.addEventListener("submit", async function (event) {

    // Prevent the browser's default form submission.
    event.preventDefault();

    hideLoginMessage();

    // Read the form values.
    const email = emailInput.value.trim();
    const password = passwordInput.value;

    // Show loading state.
    loginButton.disabled = true;
    loginButton.textContent = "Signing in...";

    try {

        // Send login request to FastAPI.
        // safeFetch reports an unreachable server with a readable message.
        const response = await safeFetch("/api/auth/login", {

            method: "POST",

            headers: {
                "Content-Type": "application/x-www-form-urlencoded"
            },

            // FastAPI OAuth2 expects the field name "username".
            body: new URLSearchParams({
                username: email,
                password: password
            })

        });


        // Handle unsuccessful authentication.
        if (!response.ok) {

            if (response.status === 401) {
                throw new Error("Incorrect email or password.");
            }

            // Too many attempts: a friendly message with the wait from
            // Retry-After. The server's own text is not shown.
            if (response.status === 429) {
                throw new Error(rateLimitMessage(response));
            }

            throw new Error(
                await getApiErrorMessage(
                    response,
                    "Login failed. Please try again."
                )
            );

        }


        // Read the API response (throws a readable error if invalid).
        const responseData = await readJsonResponse(response);


        // Verify that the response contains an access token.
        if (!responseData || !responseData.access_token) {
            throw new Error("The server did not return an access token.");
        }


        // Store the token for this browser tab's session.
        setAccessToken(responseData.access_token);


        // Clear the password field.
        passwordInput.value = "";

        // Redirect to the authenticated dashboard.
        window.location.assign("/dashboard.html");


    } catch (error) {

        // Display the error to the user.
        showLoginMessage(
            error.message || "Unable to connect to the server."
        );

    } finally {

        // Restore the login button.
        loginButton.disabled = false;
        loginButton.textContent = "Sign In";

    }

});
