# IT Policy

**Document Type:** Policy  
**Department:** IT / Technology  
**Effective Date:** January 1, 2025  
**Version:** 2.8

---

## IT

### Purpose

This policy governs the use of Acme Corp's information technology resources, including hardware, software, networks, and data. The goal is to protect company assets and ensure a secure and productive working environment.

### Scope

This policy applies to all employees, contractors, and third parties who access Acme Corp's IT systems and infrastructure.

---

## Company Devices and Hardware

### Laptop and Equipment Issuance

Upon joining, each employee is issued a company laptop (MacBook Pro 14" or Dell XPS 15, depending on role) and peripherals. Employees are responsible for the safekeeping of all assigned equipment.

- Devices must not be physically modified or tampered with.
- Loss or theft of a device must be reported to IT within **2 hours** of discovery.
- Employees who damage company equipment through negligence may be liable for repair costs.

### Software Installation

Only IT-approved software may be installed on company devices. Installation of unauthorized software is prohibited and may result in disciplinary action. To request new software, submit a ticket via the IT Service Desk portal.

Approved standard software includes:
- Microsoft 365 Suite (Word, Excel, PowerPoint, Teams, Outlook)
- Slack
- Zoom
- Chrome, Firefox, Safari
- VS Code (for engineering roles)
- Postman (for engineering roles)

### Hardware Returns

All company hardware must be returned upon termination of employment. Equipment must be returned in the condition it was issued (normal wear and tear excepted). Failure to return equipment may result in deductions from final pay or legal action.

---

## Network and VPN Access

### Corporate Network

Employees working on-site should connect to the `ACMECORP_CORP` Wi-Fi network. Guest devices (personal phones, personal laptops) must use the `ACMECORP_GUEST` network and may not access internal resources.

### VPN

When working remotely, employees must connect to the company network via **Cisco AnyConnect VPN** before accessing any internal systems.

- VPN credentials are provisioned by IT during onboarding.
- Connecting to internal systems (email, JIRA, HR portal, code repositories) without VPN on a non-office network is strictly prohibited.
- If you experience VPN connectivity issues, contact the IT Help Desk immediately.

---

## Password and Account Security

### Password Requirements

All passwords for company accounts must meet the following requirements:
- Minimum length: **12 characters**
- Must include: uppercase letters, lowercase letters, numbers, and at least one special character
- Passwords must not include the employee's name, username, or common dictionary words

### Multi-Factor Authentication (MFA)

MFA is mandatory for all company accounts, including email, HR portal, VPN, and code repositories. Employees must use an authenticator app (Google Authenticator or Microsoft Authenticator) for MFA. SMS-based MFA is not permitted.

### Password Management

Employees are encouraged to use **1Password** (company-licensed) for storing and managing passwords. Passwords must never be written down, shared via email or chat, or reused across accounts.

### Account Compromise

If you suspect your account has been compromised, notify the IT Security team immediately at security@acmecorp.com and change your password from a secure device.

---

## Data Security and Classification

### Data Classification Levels

| Level | Description | Examples |
|---|---|---|
| Public | Information cleared for public release | Marketing materials |
| Internal | For employees only | Internal memos, org charts |
| Confidential | Restricted access | Customer data, financial data |
| Restricted | Highest sensitivity | Trade secrets, PII |

### Data Handling Rules

- Confidential and Restricted data must be encrypted at rest and in transit.
- Do not store sensitive data on personal devices or personal cloud storage (Google Drive personal, Dropbox personal).
- When sharing data externally, use only approved secure file transfer methods.

---

## Acceptable Use

### Prohibited Activities

The following activities are strictly prohibited on company systems:
- Accessing, downloading, or distributing illegal content
- Mining cryptocurrency
- Running unauthorized servers or peer-to-peer file sharing applications
- Bypassing security controls or attempting unauthorized access to any system
- Using company resources for personal business ventures

### Personal Use

Incidental personal use of company resources is permitted, provided it:
- Does not interfere with work duties
- Does not involve prohibited content
- Does not consume excessive bandwidth or storage

---

## IT Support

### IT Help Desk

For hardware, software, and network issues:
- **Portal**: it.acmecorp.com/helpdesk
- **Email**: helpdesk@acmecorp.com
- **Phone**: ext. 2200
- **Hours**: Monday–Friday, 8:00 AM – 8:00 PM

### Priority Levels

| Priority | Response Time | Example |
|---|---|---|
| P1 – Critical | 1 hour | System-wide outage |
| P2 – High | 4 hours | VPN down for a team |
| P3 – Medium | 1 business day | Laptop performance issue |
| P4 – Low | 3 business days | New software request |

---

*For urgent security issues, contact security@acmecorp.com (24/7).*

*Last updated: January 2025 | IT Department, Acme Corp*
