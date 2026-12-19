"use client";

import React, { useEffect, useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import { submitClinicalLogin, submitClinicalRegistration } from "@/services/auth";

const SLIDESHOW_IMAGES = [
  "/images/slide-1.jpg",
  "/images/slide-2.jpg",
  "/images/slide-3.jpg",
  "/images/slide-4.jpg",
  "/images/slide-5.jpg",
  "/images/slide-6.jpg",
];

const SLIDE_INTERVAL_MS = 2500;

export function HomeAuthView() {
  const { completeLogin } = useRetinaGuard();

  const [slideIndex, setSlideIndex] = useState(0);
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Login state (passwords cleared immediately after submit; never persisted)
  const [loginEmail, setLoginEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  // Sign-up state
  const [fullName, setFullName] = useState("");
  const [signupEmail, setSignupEmail] = useState("");
  const [signupHospitalCode, setSignupHospitalCode] = useState("");
  const [signupPassword, setSignupPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showSignupPassword, setShowSignupPassword] = useState(false);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Continuous 2.5-second background slideshow across all 6 clinical photographs
  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (mediaQuery.matches) return;

    const timer = window.setInterval(() => {
      setSlideIndex((prev) => (prev + 1) % SLIDESHOW_IMAGES.length);
    }, SLIDE_INTERVAL_MS);

    return () => window.clearInterval(timer);
  }, []);

  const switchMode = (next: "login" | "signup") => {
    setErrorMsg(null);
    setStatusMsg(null);
    setPassword("");
    setSignupPassword("");
    setConfirmPassword("");
    setMode(next);
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIsSubmitting(true);

    const outcome = await submitClinicalLogin({ email: loginEmail, password });
    setPassword("");
    setIsSubmitting(false);

    if (!outcome.ok || !outcome.doctor) {
      setErrorMsg(outcome.error || "Sign in failed.");
      return;
    }

    completeLogin(outcome.doctor);
  };

  const handleSignUp = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIsSubmitting(true);

    const outcome = await submitClinicalRegistration({
      fullName,
      email: signupEmail,
      hospitalCode: signupHospitalCode,
      password: signupPassword,
      confirmPassword,
    });
    setSignupPassword("");
    setConfirmPassword("");
    setIsSubmitting(false);

    if (!outcome.ok) {
      setErrorMsg(outcome.error || "Registration failed.");
      return;
    }

    setLoginEmail(outcome.doctor?.email || signupEmail.trim().toLowerCase());
    setFullName("");
    setSignupEmail("");
    setSignupHospitalCode("");
    setMode("login");
    setStatusMsg(
      outcome.message ||
        "Registration submitted. A hospital administrator must approve your account before you can sign in."
    );
  };

  return (
    <div className="rg-auth-page">
      {/* Full-screen 2.5-second continuous clinical photography slideshow */}
      <div className="rg-slideshow" aria-hidden="true">
        {SLIDESHOW_IMAGES.map((src, idx) => (
          <div
            key={src}
            className={`rg-slideshow-frame ${idx === slideIndex ? "is-active" : ""}`}
            style={{ backgroundImage: `url(${src})` }}
          />
        ))}
        <div className="rg-slideshow-overlay" />
      </div>

      {/* Centered brand + minimal login/signup card */}
      <main className="rg-auth-center">
        <div className="rg-auth-brand">
          <h1 className="rg-auth-brand-title">RetinaGuard</h1>
          <p className="rg-auth-brand-tagline">Clinical AI Decision Support</p>
        </div>

        <section
          className="rg-login-card"
          aria-label={mode === "login" ? "Clinical Login" : "Sign Up"}
        >
          <h2 className="rg-login-heading">
            {mode === "login" ? "Clinical Login" : "Sign Up"}
          </h2>

          {errorMsg && (
            <div className="rg-form-message is-error" role="alert">
              {errorMsg}
            </div>
          )}

          {statusMsg && (
            <div className="rg-form-message is-status" role="status">
              {statusMsg}
            </div>
          )}

          {mode === "login" ? (
            <form onSubmit={handleLogin} noValidate className="rg-login-form">
              <div className="rg-input-group">
                <label htmlFor="login-email">Email Address</label>
                <input
                  id="login-email"
                  name="email"
                  type="email"
                  autoComplete="email"
                  placeholder="doctor@example.com"
                  value={loginEmail}
                  onChange={(e) => setLoginEmail(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="login-password">Password</label>
                <div className="rg-password-field">
                  <input
                    id="login-password"
                    name="password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    placeholder="Enter your password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                  />
                  <button
                    type="button"
                    className="rg-password-toggle"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowPassword((v) => !v)}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <button
                type="submit"
                className="rg-btn rg-btn-primary rg-btn-full"
                disabled={isSubmitting}
              >
                {isSubmitting ? "Signing In..." : "Sign In"}
              </button>

              <p className="rg-login-footer">
                Don&apos;t have an account?{" "}
                <button
                  type="button"
                  className="rg-text-link"
                  onClick={() => switchMode("signup")}
                >
                  Sign Up
                </button>
              </p>
            </form>
          ) : (
            <form onSubmit={handleSignUp} noValidate className="rg-login-form">
              <div className="rg-input-group">
                <label htmlFor="signup-fullname">Full Name</label>
                <input
                  id="signup-fullname"
                  name="fullName"
                  type="text"
                  autoComplete="name"
                  placeholder="Dr. Full Name"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-email">Email Address</label>
                <input
                  id="signup-email"
                  name="signupEmail"
                  type="email"
                  autoComplete="email"
                  placeholder="doctor@example.com"
                  value={signupEmail}
                  onChange={(e) => setSignupEmail(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-hospital-code">Hospital Code</label>
                <input
                  id="signup-hospital-code"
                  name="signupHospitalCode"
                  type="text"
                  autoComplete="organization"
                  placeholder="Enter your Hospital Code (e.g. ASTER)"
                  value={signupHospitalCode}
                  onChange={(e) => setSignupHospitalCode(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-password">Password</label>
                <div className="rg-password-field">
                  <input
                    id="signup-password"
                    name="signupPassword"
                    type={showSignupPassword ? "text" : "password"}
                    autoComplete="new-password"
                    placeholder="Minimum 8 characters"
                    value={signupPassword}
                    onChange={(e) => setSignupPassword(e.target.value)}
                    required
                  />
                  <button
                    type="button"
                    className="rg-password-toggle"
                    aria-label={showSignupPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowSignupPassword((v) => !v)}
                  >
                    {showSignupPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-confirm-password">Confirm Password</label>
                <input
                  id="signup-confirm-password"
                  name="confirmPassword"
                  type={showSignupPassword ? "text" : "password"}
                  autoComplete="new-password"
                  placeholder="Confirm your password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                />
              </div>

              <button
                type="submit"
                className="rg-btn rg-btn-primary rg-btn-full"
                disabled={isSubmitting}
              >
                {isSubmitting ? "Creating Account..." : "Sign Up"}
              </button>

              <p className="rg-login-footer">
                Already have an account?{" "}
                <button
                  type="button"
                  className="rg-text-link"
                  onClick={() => switchMode("login")}
                >
                  Sign In
                </button>
              </p>
            </form>
          )}
        </section>
      </main>
    </div>
  );
}
